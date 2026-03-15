import os
import json
import pickle
import numpy as np
import pandas as pd

import optuna
import xgboost as xgb

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier, VotingClassifier, IsolationForest
from sklearn.svm import SVC
from sklearn.feature_selection import RFECV

from sklearn.metrics import (
    accuracy_score, classification_report, f1_score,
    confusion_matrix, average_precision_score
)
from sklearn.preprocessing import label_binarize
import matplotlib.pyplot as plt

# ==========================================
# 📂 설정
# ==========================================
SEED = 42
np.random.seed(SEED)

csv_file = "squat_data.csv"
model_file = "squat_model_universe.pkl"
gatekeeper_file = "squat_gatekeeper.pkl"

label_map = {
    0: "Good", 1: "Knee In", 2: "Hip Shift", 3: "Round Back", 4: "Heel Raise",
    5: "Knee Out", 6: "Uneven", 7: "Narrow", 8: "Shaking"
}

feature_columns = [
    "trunk_angle", "hip_angle", "knee_l_ratio", "knee_r_ratio",
    "hip_shift_ratio", "foot_width_ratio", "foot_diff_ratio", "view_angle_ratio"
]

# ==========================================
# 1) 데이터 로드
# ==========================================
if not os.path.exists(csv_file):
    raise SystemExit(f"❌ '{csv_file}'가 없어요!")

df = pd.read_csv(csv_file)
print(f"📊 데이터 수: {len(df)}개")

# ✅ 라벨 숫자 강제(제출용 안정)
df["label"] = df["label"].astype(int)

# ✅ feature 누락 체크
missing = [c for c in feature_columns if c not in df.columns]
if missing:
    raise SystemExit(f"❌ CSV에 feature 컬럼 누락: {missing}")

X = df[feature_columns].fillna(0)
y = df["label"]

unique_labels = sorted(y.unique().tolist())
target_names = [label_map.get(i, f"Class {i}") for i in unique_labels]
print("🧾 labels:", unique_labels)
print("🧾 names :", target_names)

# ==========================================
# 2) Gatekeeper (IsolationForest)
# ==========================================
print("\n🛡️ Gatekeeper 훈련 중...")
gatekeeper = IsolationForest(n_estimators=100, contamination=0.01, random_state=SEED)
gatekeeper.fit(X)

with open(gatekeeper_file, "wb") as f:
    pickle.dump(gatekeeper, f)
print(f"✅ Gatekeeper 저장: {gatekeeper_file}")

# ==========================================
# 3) Feature Selection (RFECV)
#    ✅ 제출용은 "train에서만" 선택하는 게 정석 (데이터 누수 방지)
# ==========================================
X_train_fs, X_test_fs, y_train_fs, y_test_fs = train_test_split(
    X, y, test_size=0.2, random_state=SEED, stratify=y
)

print("\n✂️ Feature Selection (RFECV) 중...")
temp_model = RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1)
selector = RFECV(
    estimator=temp_model,
    step=1,
    cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
    scoring="f1_macro",
    n_jobs=-1,
)
selector.fit(X_train_fs, y_train_fs)

selected_features = [f for f, s in zip(feature_columns, selector.support_) if s]
if not selected_features:
    selected_features = feature_columns[:]  # 방어
print(f"✨ 채택된 힌트({len(selected_features)}): {selected_features}")

X_train_fs = X_train_fs[selected_features]
X_test_fs = X_test_fs[selected_features]

# ==========================================
# 4) Data Augmentation (train만)
# ==========================================
def augment_data(X_data: pd.DataFrame, y_data: pd.Series, noise_level=0.02, multiplier=3):
    X_aug_list = [X_data.reset_index(drop=True)]
    y_aug_list = [y_data.reset_index(drop=True)]
    for _ in range(multiplier):
        noise = np.random.normal(0, noise_level, X_data.shape)
        X_noisy = X_data.values + noise
        X_aug_list.append(pd.DataFrame(X_noisy, columns=X_data.columns))
        y_aug_list.append(y_data.reset_index(drop=True))
    return pd.concat(X_aug_list, ignore_index=True), pd.concat(y_aug_list, ignore_index=True)

X_train, y_train = augment_data(X_train_fs, y_train_fs, noise_level=0.02, multiplier=3)
X_test, y_test = X_test_fs, y_test_fs
print(f"💪 증식 완료: train={len(X_train)} / test={len(X_test)}")

# ==========================================
# 5) Optuna + 앙상블 튜닝
# ==========================================
def objective(trial):
    rf_n = trial.suggest_int("rf_n", 100, 400)
    rf_d = trial.suggest_int("rf_d", 10, 30)

    xgb_n = trial.suggest_int("xgb_n", 100, 400)
    xgb_lr = trial.suggest_float("xgb_lr", 0.01, 0.2)
    xgb_d = trial.suggest_int("xgb_d", 3, 12)

    svm_c = trial.suggest_float("svm_c", 0.1, 50.0, log=True)

    clf1 = RandomForestClassifier(
        n_estimators=rf_n, max_depth=rf_d, class_weight="balanced",
        random_state=SEED, n_jobs=-1
    )
    clf2 = xgb.XGBClassifier(
        n_estimators=xgb_n, learning_rate=xgb_lr, max_depth=xgb_d,
        objective="multi:softprob", eval_metric="mlogloss",
        random_state=SEED, n_jobs=-1
    )
    clf3 = SVC(C=svm_c, probability=True, class_weight="balanced", random_state=SEED)

    eclf = VotingClassifier(estimators=[("rf", clf1), ("xgb", clf2), ("svm", clf3)], voting="soft", n_jobs=-1)
    return cross_val_score(eclf, X_train, y_train, cv=3, scoring="f1_macro").mean()

print("\n🔥 Optuna 튜닝 시작...")
study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=30)
print("🎉 Best params:", study.best_params)

# ==========================================
# 6) 최종 모델 학습 + 평가
# ==========================================
bp = study.best_params
best_rf = RandomForestClassifier(
    n_estimators=bp["rf_n"], max_depth=bp["rf_d"], class_weight="balanced",
    random_state=SEED, n_jobs=-1
)
best_xgb = xgb.XGBClassifier(
    n_estimators=bp["xgb_n"], learning_rate=bp["xgb_lr"], max_depth=bp["xgb_d"],
    objective="multi:softprob", eval_metric="mlogloss",
    random_state=SEED, n_jobs=-1
)
best_svm = SVC(C=bp["svm_c"], probability=True, class_weight="balanced", random_state=SEED)

final_ensemble = VotingClassifier(
    estimators=[("rf", best_rf), ("xgb", best_xgb), ("svm", best_svm)],
    voting="soft", n_jobs=-1
)
final_ensemble.fit(X_train, y_train)

y_pred = final_ensemble.predict(X_test)
acc = accuracy_score(y_test, y_pred) * 100
macro_f1 = f1_score(y_test, y_pred, average="macro") * 100

print(f"\n🌌 정확도: {acc:.2f}%")
print(f"❤️ Macro F1: {macro_f1:.2f}%")
print("\n[상세 성적표]")
print(classification_report(y_test, y_pred, labels=unique_labels, target_names=target_names))

# ==========================================
# 7) Confusion Matrix 저장
# ==========================================
cm = confusion_matrix(y_test, y_pred, labels=unique_labels)

plt.figure(figsize=(10, 8))
plt.imshow(cm)
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.xticks(range(len(target_names)), target_names, rotation=45, ha="right")
plt.yticks(range(len(target_names)), target_names)
plt.colorbar()
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=200)
plt.close()
print("✅ confusion_matrix.png 저장 완료")

# ==========================================
# 8) mAP (OvR mean AP) 계산
#    ✅ 클래스별 AP 평균 = mAP처럼 제출 가능(분류 버전)
# ==========================================
proba = final_ensemble.predict_proba(X_test)
Y_true = label_binarize(y_test, classes=unique_labels)

ap_per_class = {}
for i, lab in enumerate(unique_labels):
    ap = average_precision_score(Y_true[:, i], proba[:, i])
    ap_per_class[target_names[i]] = float(ap)

mAP = float(np.mean(list(ap_per_class.values())))
print(f"📌 mAP(OvR mean AP): {mAP:.4f}")
print("📌 AP per class:", ap_per_class)

# ==========================================
# 9) 결과 저장 (제출용 json)
# ==========================================
result_payload = {
    "accuracy": float(acc),
    "macro_f1": float(macro_f1),
    "mAP_ovr": float(mAP),
    "ap_per_class": ap_per_class,
    "selected_features": selected_features,
    "best_params": study.best_params,
    "labels": unique_labels,
    "label_names": target_names,
}

with open("train_results.json", "w", encoding="utf-8") as f:
    json.dump(result_payload, f, ensure_ascii=False, indent=2)
print("✅ train_results.json 저장 완료")

# ==========================================
# 10) 모델 저장 (run_app에서 feature_names 필요)
# ==========================================
save_data = {
    "model": final_ensemble,
    "feature_names": selected_features,
}
with open(model_file, "wb") as f:
    pickle.dump(save_data, f)
print(f"💾 모델 저장 완료: {model_file}")

print("👉 이제 'squat_gatekeeper.pkl' + 'squat_model_universe.pkl'을 실행 PC로 옮기면 끝!")
