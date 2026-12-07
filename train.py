import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def create_dataset(n_samples: int = 1500, random_state: int = 42) -> pd.DataFrame:
    """중고차 가격 예측을 위한 학습용 데이터셋을 생성합니다."""
    rng = np.random.default_rng(random_state)

    # 연식 (2010 ~ 2025년), 주행거리 (만 km), 엔진 배기량 (cc), 사고 횟수
    year = rng.integers(2010, 2026, size=n_samples)
    mileage_10k = rng.uniform(0.5, 25.0, size=n_samples)
    engine_cc = rng.choice([1000, 1600, 2000, 2500, 3000], size=n_samples, p=[0.1, 0.3, 0.3, 0.15, 0.15])
    accidents = rng.choice([0, 1, 2, 3], size=n_samples, p=[0.65, 0.22, 0.09, 0.04])

    car_age = 2026 - year

    # 가격 (단위: 만 원) - 회귀 목표 변수
    base_price = (
        1200.0
        + engine_cc * 0.85
        - car_age * 115.0
        - mileage_10k * 28.0
        - accidents * 180.0
        + (engine_cc / 1000.0) * (15 - np.minimum(car_age, 15)) * 18.0
    )
    noise = rng.normal(0, 140.0, size=n_samples)
    price_10k = np.maximum(150.0, base_price + noise)

    df = pd.DataFrame({
        "year": year,
        "mileage_10k": np.round(mileage_10k, 2),
        "engine_cc": engine_cc,
        "accidents": accidents,
        "price_10k": np.round(price_10k, 1),
    })

    # 의도적으로 소수의 결측치를 넣어 전처리 과정을 포함합니다.
    missing_idx = rng.choice(n_samples, size=15, replace=False)
    df.loc[missing_idx[:8], "mileage_10k"] = np.nan
    df.loc[missing_idx[8:], "engine_cc"] = np.nan

    return df


def preprocess_data(df: pd.DataFrame):
    """결측치 처리 및 파생 변수 생성을 수행합니다."""
    clean_df = df.copy()

    # 결측치를 중앙값으로 대체
    clean_df["mileage_10k"] = clean_df["mileage_10k"].fillna(clean_df["mileage_10k"].median())
    clean_df["engine_cc"] = clean_df["engine_cc"].fillna(clean_df["engine_cc"].median())

    # 파생 변수: 차량 연식 및 연평균 주행거리
    clean_df["car_age"] = 2026 - clean_df["year"]
    clean_df["annual_mileage_10k"] = clean_df["mileage_10k"] / np.maximum(clean_df["car_age"], 1)

    feature_cols = [
        "year",
        "mileage_10k",
        "engine_cc",
        "accidents",
        "car_age",
        "annual_mileage_10k",
    ]
    X = clean_df[feature_cols]
    y = clean_df["price_10k"]
    return X, y


def main():
    print("=== 중고차 가격 예측 모델 학습 시작 ===")
    df = create_dataset()
    df.to_csv("car_prices.csv", index=False, encoding="utf-8-sig")
    print("데이터셋 저장 완료: car_prices.csv")

    X, y = preprocess_data(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 여러 알고리즘 성능 비교
    candidates = {
        "Ridge 회귀": Pipeline([
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=1.0)),
        ]),
        "랜덤 포레스트": RandomForestRegressor(n_estimators=100, random_state=42),
        "그래디언트 부스팅": GradientBoostingRegressor(random_state=42),
    }

    print("\n[알고리즘별 테스트 성능 비교]")
    for name, estimator in candidates.items():
        estimator.fit(X_train, y_train)
        preds = estimator.predict(X_test)
        r2 = r2_score(y_test, preds)
        mae = mean_absolute_error(y_test, preds)
        print(f"- {name}: R2 점수(정확도 지표) = {r2 * 100:.2f}%, MAE = {mae:.1f}만 원")

    # 하이퍼파라미터 튜닝 (GradientBoostingRegressor)
    param_grid = {
        "n_estimators": [100, 150],
        "learning_rate": [0.05, 0.1],
        "max_depth": [3, 4],
    }
    grid_search = GridSearchCV(
        estimator=GradientBoostingRegressor(random_state=42),
        param_grid=param_grid,
        cv=3,
        scoring="r2",
        n_jobs=-1,
    )
    grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_
    best_preds = best_model.predict(X_test)
    best_r2 = r2_score(y_test, best_preds)
    best_mae = mean_absolute_error(y_test, best_preds)

    print("\n[하이퍼파라미터 튜닝 결과]")
    print("최적 파라미터:", grid_search.best_params_)
    print(f"최종 모델 R2 점수: {best_r2 * 100:.2f}% (목표 기준 80% 이상 충족 여부: {'충족' if best_r2 >= 0.80 else '미달'})")
    print(f"최종 모델 평균 절대 오차(MAE): {best_mae:.1f}만 원")

    # joblib을 이용해 모델 및 피처 목록 저장
    artifact = {
        "model": best_model,
        "feature_cols": list(X.columns),
        "r2_score": float(best_r2),
        "mae": float(best_mae),
    }
    joblib.dump(artifact, "car_price_model.joblib")
    print("\n모델 저장 완료: car_price_model.joblib")


if __name__ == "__main__":
    main()
