import joblib
import pandas as pd

MODEL_PATH = "car_price_model.joblib"


def load_model_artifact():
    """저장된 joblib 모델 파일을 불러옵니다."""
    return joblib.load(MODEL_PATH)


def build_feature_row(year: int, mileage_10k: float, engine_cc: int, accidents: int) -> pd.DataFrame:
    """사용자 입력값을 모델 입력 형태(DataFrame)로 변환합니다."""
    car_age = 2026 - year
    annual_mileage_10k = mileage_10k / max(car_age, 1)
    return pd.DataFrame([{
        "year": year,
        "mileage_10k": mileage_10k,
        "engine_cc": engine_cc,
        "accidents": accidents,
        "car_age": car_age,
        "annual_mileage_10k": annual_mileage_10k,
    }])


def predict_car_price(artifact, year: int, mileage_10k: float, engine_cc: int, accidents: int) -> float:
    """입력한 차량 조건을 바탕으로 예상 중고차 가격(만 원)을 예측합니다."""
    model = artifact["model"]
    feature_cols = artifact["feature_cols"]
    X_input = build_feature_row(year, mileage_10k, engine_cc, accidents)[feature_cols]
    predicted_price = float(model.predict(X_input)[0])
    return max(100.0, predicted_price)


def run_feature_1(artifact):
    """세부 기능 1: 예상 중고차 시세 계산"""
    print("\n--- [1번 기능] 예상 중고차 시세 계산 ---")
    year = int(input("연식을 입력하세요 (예: 2021): "))
    mileage_10k = float(input("현재 주행거리(만 km)를 입력하세요 (예: 4.5): "))
    engine_cc = int(input("엔진 배기량(cc)을 입력하세요 (예: 2000): "))
    accidents = int(input("사고 횟수를 입력하세요 (예: 0): "))

    price = predict_car_price(artifact, year, mileage_10k, engine_cc, accidents)
    print(f"=> 예측 중고차 시세는 약 {price:,.1f}만 원입니다.")


def run_feature_2(artifact):
    """세부 기능 2: 추가 주행거리로 인한 예상 감가 금액 계산"""
    print("\n--- [2번 기능] 추가 주행거리 감가 예상 계산 ---")
    year = int(input("연식을 입력하세요 (예: 2020): "))
    current_mileage = float(input("현재 주행거리(만 km)를 입력하세요 (예: 5.0): "))
    extra_mileage = float(input("앞으로 추가로 탈 주행거리(만 km)를 입력하세요 (예: 3.0): "))
    engine_cc = int(input("엔진 배기량(cc)을 입력하세요 (예: 1600): "))
    accidents = int(input("사고 횟수를 입력하세요 (예: 1): "))

    now_price = predict_car_price(artifact, year, current_mileage, engine_cc, accidents)
    future_price = predict_car_price(artifact, year, current_mileage + extra_mileage, engine_cc, accidents)
    depreciation = max(0.0, now_price - future_price)

    print(f"=> 현재 예상 시세: {now_price:,.1f}만 원")
    print(f"=> {extra_mileage:.1f}만 km 추가 주행 후 예상 시세: {future_price:,.1f}만 원")
    print(f"=> 예상 감가 금액: 약 {depreciation:,.1f}만 원")


def run_feature_3(artifact):
    """세부 기능 3: 목표 예산 기준 연식/주행거리 시나리오 비교"""
    print("\n--- [3번 기능] 예산 기준 차량 조건 비교 ---")
    budget = float(input("희망 예산(만 원)을 입력하세요 (예: 1500): "))
    engine_cc = int(input("원하는 엔진 배기량(cc)을 입력하세요 (예: 2000): "))
    accidents = int(input("최대 허용 사고 횟수를 입력하세요 (예: 0): "))

    scenarios = [
        ("최근 연식 + 적은 주행", 2022, 4.0),
        ("중간 연식 + 보통 주행", 2019, 8.0),
        ("오래된 연식 + 많은 주행", 2016, 13.0),
    ]

    print(f"\n[예산 {budget:,.0f}만 원 기준 비교 결과 | 배기량 {engine_cc}cc, 사고 {accidents}회 이하]")
    for label, yr, mil in scenarios:
        est_price = predict_car_price(artifact, yr, mil, engine_cc, accidents)
        status = "예산 이내" if est_price <= budget else f"예산 초과 (+{est_price - budget:,.1f}만 원)"
        print(f"- {label} ({yr}년, {mil:.1f}만 km): 예상 {est_price:,.1f}만 원 [{status}]")


def main():
    artifact = load_model_artifact()
    print("=========================================")
    print("  중고차 가격 예측 서비스 (CLI 프로그램)")
    print(f"  모델 검증 R2 점수: {artifact['r2_score'] * 100:.2f}%")
    print("=========================================")

    while True:
        print("\n원하는 기능을 선택하세요:")
        print("1. 예상 중고차 시세 계산")
        print("2. 추가 주행거리 감가 예상 계산")
        print("3. 예산 기준 차량 조건 비교")
        print("0. 종료")

        choice = input("메뉴 번호 입력: ").strip()
        if choice == "1":
            run_feature_1(artifact)
        elif choice == "2":
            run_feature_2(artifact)
        elif choice == "3":
            run_feature_3(artifact)
        elif choice == "0":
            print("프로그램을 종료합니다.")
            break
        else:
            print("잘못된 입력입니다. 0부터 3 사이의 숫자를 입력하세요.")


if __name__ == "__main__":
    main()