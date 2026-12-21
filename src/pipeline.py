"""이커머스 거래 데이터 분석 파이프라인.

거래 데이터(CSV)와 상품 이미지 데이터(IDX)를 받아
전처리 → 피처 엔지니어링 → 요약 통계 → RFM 고객 세분화를 수행한다.

매개변수화 원칙:
    파일 경로, 날짜 형식, 열 이름, 이상치 임계값, 대치 전략, 그룹 기준 열,
    난수 seed, RFM 구간 수, Recency 기준일을 코드에 박아 두지 않고 인자로 받는다.
    - 재사용성: 열 이름이나 기간이 다른 거래 데이터에도 코드 수정 없이 쓸 수 있다.
    - 실험: threshold=3.0, strategy="group_mean"처럼 값만 바꿔 결과를 비교할 수 있다.
    - 재현성: seed를 고정하면 이미지 배정 결과가 매번 같다.
    - 이식성: 경로를 인자로 받아 실행 위치(노트북, 스크립트)가 달라도 동작한다.

사용 예:
    analyzer = DataAnalyzer("data/online_retail.csv", "data/t10k-images-idx3-ubyte.gz")
    analyzer.load_data().load_images()
    analyzer.handle_missing_values().filter_valid_sales()
    analyzer.add_text_features().add_image_features()
    rfm = analyzer.calculate_rfm()
"""

import gzip
from pathlib import Path

import numpy as np
import pandas as pd


class DataAnalyzer:
    """거래·이미지 데이터를 받아 전처리, 피처 엔지니어링, 통계, RFM 분석을 수행한다.

    메서드별 역할:
        load_data              CSV를 읽고 날짜를 변환한다
        load_images            IDX 이미지 파일을 (장, 행, 열) 배열로 읽는다
        handle_missing_values  잘못된 값을 결측으로 보고 그룹 통계로 대치한다 (별칭: handle_missing)
        detect_outliers        IQR로 이상치 여부와 정상 범위를 돌려준다
        clip_outliers          이상치를 경계값으로 바꾼 새 열을 추가한다
        filter_valid_sales     취소 건을 빼고 매출액(TotalPrice) 열을 추가한다
        add_text_features      상품명 길이·단어 수 열을 추가한다
        compute_image_features 이미지별 평균·표준편차를 벡터 연산으로 계산한다
        add_image_features     상품마다 이미지를 배정해 이미지 피처 열을 추가한다
        summary_statistics     평균·중앙값·표준편차·사분위수 표를 돌려준다
        correlation            상관계수 행렬을 돌려준다
        calculate_rfm          고객별 RFM 값·점수·세그먼트를 계산한다
        segment_customers      R·F·M 점수로 세그먼트 이름을 정한다
        segment_summary        세그먼트별 고객 수·평균 RFM·매출 비중을 돌려준다

    전처리 메서드(load_*, handle_missing_values, filter_valid_sales, add_*)는
    self.df를 바꾸고 self를 돌려준다. 그래서 analyzer.load_data().handle_missing_values()처럼
    이어서 호출할 수 있다. 분석 메서드(detect_outliers, summary_statistics, calculate_rfm 등)는
    결과를 돌려준다.
    """

    def __init__(self, data_path, image_path=None, date_format="%m/%d/%Y %H:%M"):
        self.data_path = Path(data_path)
        self.image_path = Path(image_path) if image_path else None
        self.date_format = date_format

        self.raw = None      # 원본 거래 데이터 (변경하지 않음)
        self.df = None       # 정리 중인 거래 데이터
        self.images = None   # (이미지 수, 행, 열) 배열
        self.rfm = None      # 고객별 RFM 결과

    # ------------------------------------------------------------------
    # 1. 데이터 로드
    # ------------------------------------------------------------------
    def load_data(self, date_col="InvoiceDate"):
        """CSV를 읽고 날짜 열을 날짜 타입으로 바꾼다. 원본은 self.raw에 보관한다."""
        self.raw = pd.read_csv(self.data_path)
        self.raw[date_col] = pd.to_datetime(self.raw[date_col], format=self.date_format)
        self.df = self.raw.copy()
        return self

    def load_images(self, header_size=16, image_shape=(28, 28)):
        """gzip으로 압축된 IDX 이미지 파일을 (이미지 수, 행, 열) 배열로 읽는다."""
        if self.image_path is None:
            raise ValueError("image_path가 지정되지 않았습니다.")

        with gzip.open(self.image_path, "rb") as f:
            raw = f.read()

        pixels = np.frombuffer(raw, dtype=np.uint8, offset=header_size)
        self.images = pixels.reshape(-1, *image_shape)
        return self

    # ------------------------------------------------------------------
    # 2. 결측치 처리
    # ------------------------------------------------------------------
    def handle_missing_values(self, column="UnitPrice", strategy="group_median",
                              group_col="StockCode", invalid_threshold=0):
        """결측치를 대치한다.

        Args:
            column: 대치할 열
            strategy: "group_median", "group_mean", "median", "mean", "drop" 중 하나
            group_col: 그룹 대치에 쓸 기준 열
            invalid_threshold: 이 값 이하는 잘못된 값으로 보고 결측치로 바꾼다. None이면 건너뜀

        대치하지 못하고 남은 결측 행은 제거한다.
        """
        df = self.df

        if invalid_threshold is not None:
            df.loc[df[column] <= invalid_threshold, column] = np.nan

        if strategy in ("group_median", "group_mean"):
            stat = strategy.split("_")[1]
            fill_values = df.groupby(group_col)[column].transform(stat)
        elif strategy in ("median", "mean"):
            fill_values = getattr(df[column], strategy)()
        elif strategy == "drop":
            fill_values = None
        else:
            raise ValueError(f"지원하지 않는 strategy입니다: {strategy}")

        if fill_values is not None:
            df[column] = df[column].fillna(fill_values)

        self.df = df.dropna(subset=[column])
        return self

    def handle_missing(self, *args, **kwargs):
        """handle_missing_values의 별칭."""
        return self.handle_missing_values(*args, **kwargs)

    # ------------------------------------------------------------------
    # 3. 이상치 처리
    # ------------------------------------------------------------------
    def detect_outliers(self, column, threshold=1.5, data=None):
        """IQR 방식으로 이상치를 찾는다.

        Returns:
            (mask, lower, upper)
            mask: 행마다 이상치이면 True인 Series
            lower, upper: 정상 범위의 하한과 상한
        """
        series = (self.df if data is None else data)[column]

        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1
        lower = q1 - threshold * iqr
        upper = q3 + threshold * iqr

        mask = (series < lower) | (series > upper)
        return mask, lower, upper

    def clip_outliers(self, column, threshold=1.5, new_column=None):
        """IQR 범위를 벗어난 값을 경계값으로 바꾼 열을 추가한다. 원래 열은 그대로 둔다."""
        _, lower, upper = self.detect_outliers(column, threshold)
        new_column = new_column or f"{column}Clipped"
        self.df[new_column] = self.df[column].clip(lower, upper)
        return self

    def filter_valid_sales(self, quantity_col="Quantity", price_col="UnitPrice",
                           invoice_col="InvoiceNo"):
        """취소 건(수량 0 이하, 주문번호 C로 시작)을 빼고 매출액(TotalPrice) 열을 추가한다."""
        df = self.df
        is_cancel = df[invoice_col].astype(str).str.startswith("C")
        self.df = df[(df[quantity_col] > 0) & ~is_cancel].copy()
        self.df["TotalPrice"] = self.df[quantity_col] * self.df[price_col]
        return self

    # ------------------------------------------------------------------
    # 4. 피처 엔지니어링
    # ------------------------------------------------------------------
    def add_text_features(self, column="Description"):
        """상품명의 문자열 길이와 단어 수를 파생 변수로 추가한다."""
        self.df["DescLength"] = self.df[column].str.len()
        self.df["DescWordCount"] = self.df[column].str.split().str.len()
        return self

    def compute_image_features(self):
        """이미지마다 평균(밝기)과 표준편차(명암 대비)를 반복문 없이 계산한다.

        (장, 행, 열) 배열에서 axis=(1, 2)는 "이미지 한 장 단위"를 뜻한다.
        파이썬 반복문 대신 NumPy의 C 구현이 연속된 메모리를 한 번에 훑기 때문에 빠르다.
        """
        if self.images is None:
            raise ValueError("load_images()를 먼저 호출하세요.")

        img_mean = self.images.mean(axis=(1, 2))
        img_std = self.images.std(axis=(1, 2))
        return img_mean, img_std

    def add_image_features(self, key_col="StockCode", seed=42):
        """상품마다 이미지를 하나씩 무작위로 배정하고, 그 이미지의 평균·표준편차를 열로 추가한다.

        이미지와 상품은 원래 관련이 없으므로 합성 결합이다.
        seed를 고정해 실행할 때마다 같은 배정이 나오게 한다.
        """
        img_mean, img_std = self.compute_image_features()

        codes = np.sort(self.df[key_col].unique())
        if len(codes) > len(img_mean):
            raise ValueError("상품 수가 이미지 수보다 많습니다.")

        rng = np.random.default_rng(seed)
        picked = rng.choice(len(img_mean), size=len(codes), replace=False)

        self.df["ImageMean"] = self.df[key_col].map(pd.Series(img_mean[picked], index=codes))
        self.df["ImageStd"] = self.df[key_col].map(pd.Series(img_std[picked], index=codes))
        return self

    # ------------------------------------------------------------------
    # 5. 요약 통계
    # ------------------------------------------------------------------
    def summary_statistics(self, columns):
        """평균, 중앙값, 표준편차, 사분위수를 표로 돌려준다."""
        data = self.df[columns]
        return pd.DataFrame({
            "mean": data.mean(),
            "median": data.median(),
            "std": data.std(),
            "q1": data.quantile(0.25),
            "q3": data.quantile(0.75),
        })

    def correlation(self, columns, method="spearman"):
        """상관계수 행렬을 돌려준다. 기본은 극단값에 덜 흔들리는 스피어만 방식."""
        return self.df[columns].corr(method=method)

    # ------------------------------------------------------------------
    # 6. RFM 분석
    # ------------------------------------------------------------------
    def calculate_rfm(self, customer_col="CustomerID", date_col="InvoiceDate",
                      amount_col="TotalPrice", invoice_col="InvoiceNo",
                      reference_date=None, q=4):
        """고객별 Recency, Frequency, Monetary와 점수(1~q), 세그먼트를 계산한다.

        Args:
            reference_date: Recency 기준일. None이면 원본 데이터의 최종 거래일
            q: 점수를 나눌 구간 수 (4이면 사분위)

        - Recency: 기준일 - 마지막 구매일 (일). 작을수록 좋다.
        - Frequency: 고유 주문 수
        - Monetary: 총 구매 금액
        """
        if reference_date is None:
            reference_date = self.raw[date_col].max()

        customers = self.df.dropna(subset=[customer_col])
        rfm = customers.groupby(customer_col).agg(
            LastPurchase=(date_col, "max"),
            Frequency=(invoice_col, "nunique"),
            Monetary=(amount_col, "sum"),
        )
        rfm["Recency"] = (reference_date - rfm["LastPurchase"]).dt.days
        rfm = rfm[["Recency", "Frequency", "Monetary"]]

        labels = list(range(1, q + 1))
        # Recency는 작을수록 좋으므로 점수를 거꾸로 매긴다.
        rfm["R"] = pd.qcut(rfm["Recency"], q, labels=labels[::-1]).astype(int)
        # Frequency는 같은 값이 많아 구간 경계가 겹치므로 순위로 바꾼 뒤 나눈다.
        rfm["F"] = pd.qcut(rfm["Frequency"].rank(method="first"), q, labels=labels).astype(int)
        rfm["M"] = pd.qcut(rfm["Monetary"], q, labels=labels).astype(int)

        rfm["Segment"] = self.segment_customers(rfm, q)
        self.rfm = rfm
        return rfm

    @staticmethod
    def segment_customers(rfm, q=4):
        """R·F·M 점수로 고객을 6개 세그먼트로 나눈다. 위에 있는 조건이 먼저 적용된다."""
        high = q - 1  # 4점 척도에서 3점 이상을 "높음"으로 본다
        conditions = [
            (rfm["R"] >= high) & (rfm["F"] >= high) & (rfm["M"] >= high),  # 최근에, 자주, 많이
            rfm["R"] == 1,                                                  # 오래전에 마지막 구매
            (rfm["R"] >= high) & (rfm["F"] == 1),                           # 최근 첫 구매
            rfm["F"] >= high,                                               # 자주 사지만 VIP는 아님
            rfm["R"] == 2,                                                  # 발길이 뜸해지는 중
        ]
        names = ["VIP", "Churned", "New", "Loyal", "At Risk"]
        return np.select(conditions, names, default="Potential")

    def segment_summary(self):
        """세그먼트별 고객 수, 평균 RFM, 매출 비중을 돌려준다."""
        if self.rfm is None:
            raise ValueError("calculate_rfm()을 먼저 호출하세요.")

        summary = self.rfm.groupby("Segment").agg(
            Customers=("Recency", "size"),
            AvgRecency=("Recency", "mean"),
            AvgFrequency=("Frequency", "mean"),
            AvgMonetary=("Monetary", "mean"),
            TotalMonetary=("Monetary", "sum"),
        )
        summary["CustomerShare"] = summary["Customers"] / summary["Customers"].sum()
        summary["RevenueShare"] = summary["TotalMonetary"] / summary["TotalMonetary"].sum()
        return summary.sort_values("TotalMonetary", ascending=False)
