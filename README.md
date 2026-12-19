# 쇼핑몰 단골 고객 분석 (RFM)

온라인 쇼핑몰 거래 데이터로 "누가 자주 오고 많이 사는지"를 분석해 고객을 세분화하고, 그룹별 비즈니스 전략을 제안한다.

## 프로젝트 개요

- 수치·범주·날짜·텍스트·이미지(배열)가 섞인 데이터를 하나의 분석 흐름으로 처리한다.
- 전처리(결측치 그룹별 대치, IQR 이상치) → 피처 엔지니어링(텍스트 길이, 이미지 평균·표준편차) → 통계·시각화 → RFM 고객 세분화 순서로 진행한다.
- 분석 로직은 `src/pipeline.py`의 `DataAnalyzer` 클래스로 모듈화했고, 과정과 해석은 `notebooks/analysis_report.ipynb`에 정리했다.

## 데이터

| 데이터 | 내용 | 라이선스 |
| --- | --- | --- |
| [UCI Online Retail](https://archive.ics.uci.edu/dataset/352/online+retail) | 영국 온라인 선물용품 쇼핑몰 거래 기록 (2010-12-01 ~ 2011-12-09), 541,909행 × 8열 | CC BY 4.0 |
| [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) | 28×28 흑백 의류 이미지, 테스트 세트 1만 장 | MIT |

거래 데이터 컬럼

- `InvoiceNo`: 주문 번호 (`C`로 시작하면 취소)
- `StockCode`: 상품 코드
- `Description`: 상품명
- `Quantity`: 수량
- `InvoiceDate`: 주문 일시
- `UnitPrice`: 단가 (파운드)
- `CustomerID`: 고객 번호
- `Country`: 국가

이미지 데이터는 거래 데이터와 원래 관련이 없다. 상품(`StockCode`)마다 이미지 1장을 무작위로 배정(seed 42)한 **합성 결합**이며, 이미지 피처로는 비즈니스 해석을 하지 않는다.

## 폴더 구조

```
.
├── data/                       # 원본 데이터 (git 제외, 아래 실행 방법으로 내려받음)
├── notebooks/
│   └── analysis_report.ipynb   # 분석 리포트
├── src/
│   └── pipeline.py             # DataAnalyzer 클래스
├── requirements.txt
└── README.md
```

## 실행 방법

```bash
# 1. 가상환경과 패키지
python -m venv .venv
source .venv/Scripts/activate      # Windows (Git Bash). macOS·Linux는 .venv/bin/activate
pip install -r requirements.txt

# 2. 데이터 내려받기
mkdir -p data
curl -L -o data/online_retail.csv https://archive.ics.uci.edu/static/public/352/data.csv
curl -L -o data/t10k-images-idx3-ubyte.gz https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/t10k-images-idx3-ubyte.gz
```

3. `notebooks/analysis_report.ipynb`를 열고 커널을 `.venv`로 선택한 뒤 `Restart` → `Run All`

클래스만 사용할 때 (프로젝트 루트에서 실행):

```python
from src.pipeline import DataAnalyzer

analyzer = DataAnalyzer("data/online_retail.csv", "data/t10k-images-idx3-ubyte.gz")
analyzer.load_data().load_images()
analyzer.handle_missing_values(strategy="group_median", group_col="StockCode")
analyzer.filter_valid_sales()
analyzer.add_text_features().add_image_features()

rfm = analyzer.calculate_rfm()
print(analyzer.segment_summary())
```

## 고객 세분화 결과

정상 판매 중 `CustomerID`가 있는 거래로 고객 4,339명을 분석했다. Recency 기준일은 최종 거래일(2011-12-09)이다.

| 세그먼트 | 고객 수 | 고객 비중 | 평균 구매액 | 매출 비중 | 특징 |
| --- | --- | --- | --- | --- | --- |
| VIP | 1,319 | 30% | 4,935 | 73% | 평균 16일 전 구매, 주문 9.4회 |
| Loyal | 669 | 15% | 1,292 | 10% | 주문 4.0회로 자주 오지만 평균 65일 전 구매 |
| Churned | 1,084 | 25% | 652 | 8% | 평균 246일 전 마지막 구매 |
| Potential | 406 | 9% | 1,010 | 5% | 최근(23일 전) 2회 정도 구매, VIP 후보 |
| At Risk | 601 | 14% | 551 | 4% | 평균 83일 전, 주문 1.3회 |
| New | 260 | 6% | 395 | 1% | 최근 첫 구매 |

세그먼트 규칙 (R·F·M 각 1~4점, 위 조건부터 적용): VIP(R·F·M 모두 3점 이상) → Churned(R 1점) → New(R 3점 이상, F 1점) → Loyal(F 3점 이상) → At Risk(R 2점) → Potential(나머지)

## 비즈니스 인사이트

### 1. 매출의 73%가 고객 30%(VIP)에게서 나온다

- **근거**: VIP 1,319명(30%)이 매출의 73%를 차지한다. 평균 주문 9.4회, 평균 구매액 4,935로 전체 고객 중앙값(675)의 7배 이상이다.
- **실행**: VIP 대상 → 전용 혜택(우선 배송, 신상품 선공개)과 전담 관리 → VIP 이탈을 막아 매출 기반을 지킨다.
- **검증**: 여기서 Monetary는 취소를 빼지 않은 총구매액이라 일부 고객이 과대평가될 수 있다(예: 고객 12346은 77,184어치를 산 뒤 전량 취소). 취소를 상계한 순매출로 다시 계산해 VIP 구성이 유지되는지 확인해야 한다.

### 2. 고객 39%가 떠났거나 떠나는 중이다

- **근거**: Churned 1,084명(25%)은 마지막 구매가 평균 246일 전이고, At Risk 601명(14%)은 평균 83일 전에 1.3회 구매에 그쳤다.
- **실행**: At Risk 대상 → 마지막 구매 후 60~90일 시점에 재구매 쿠폰과 신상품 안내 발송 → Churned로 넘어가는 고객을 줄인다. 이미 떠난 Churned는 비용 대비 효과를 따져 일부만 시도한다.
- **검증**: 고객 상당수가 도매상이라 원래 구매 주기가 긴 고객일 수 있다(반증 가능성). 고객 유형별 평균 구매 간격 데이터와, 쿠폰 효과를 확인할 A/B 테스트가 필요하다.

### 3. 매출은 9~11월에 몰리고, 단가보다 수량이 매출을 좌우한다

- **근거**: 2011년 1~8월 월평균 매출은 약 72만인데 11월은 155만으로 2배 이상이며, 9~11월 3개월이 전체 매출의 34%다. 수량과 단가의 스피어만 상관계수는 -0.40(싼 상품일수록 많이 삼), 수량과 매출은 0.68이다.
- **실행**: Potential·New 대상 → 8~9월에 묶음·대량 구매 할인 캠페인 → 성수기 전에 재구매를 일으켜 VIP로 키우고 주문당 수량을 늘린다.
- **검증**: 데이터가 13개월뿐이라 이 패턴이 매년 반복되는 계절성인지 2011년만의 현상인지 판단하려면 여러 해의 데이터가 필요하다.

## 한계

- `CustomerID`가 없는 거래(정상 판매의 25%, 매출의 19%)는 RFM에서 빠졌다.
- Monetary는 취소를 상계하지 않은 총구매액이다.
- 이미지 피처는 합성 결합이라 상품 특성을 반영하지 않는다.
