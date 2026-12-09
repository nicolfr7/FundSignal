"""Regression tests for temporal purging, point-in-time history and preprocessing."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd
from sklearn.base import clone

import research.data_preparation.build_ml_dataset as builder
from research.data_preparation.prepare_training_data import load_config, load_model_data, split_rows
from research.data_preparation.preprocessing import CANDIDATES, CATEGORICAL, HISTORY, FundingCategories, clean_frame, feature_plan, make_preprocessor


def sample_features():
    rows = 5
    data = {name: ["known"] * rows if name in CATEGORICAL else [1.0] * rows for name in CANDIDATES}
    data.update(
        offering_amount=[100, 1000, 1000, 1000, 1000],
        amount_sold=[100, 900, 100, 100, 100],
        amount_remaining=[0, 100, 900, 900, 900],
        investor_count=[10, 10, 0, 10, 10],
        nonaccredited_investor_count=[2, 2, 5, 2, 2],
        previous_round_count=[0, 1, 1, 1, 1],
        previous_single_round_amount=[np.nan, 100, np.nan, 100, 100],
        previous_average_round_amount=[np.nan, 100, 200, 100, 100],
        days_since_last_round=[np.nan, 365, 365, 365, 365],
        funding_growth_rate=[np.nan, -0.4, np.nan, 0, 0],
        company_age=[10, 30, np.inf, 200, 200],
        industry=["known", "known", "rare", "future", None],
        revenue_range=["Decline to Disclose", None, "Other", "Other", "Other"],
    )
    return pd.DataFrame(data)


def sec_events():
    cases = [
        ("pre", "2016-01-01", "prior", "D", "false", 10),
        ("dup", "2016-01-02", "prior", "D", "false", 900),
        ("anchor", "2017-01-01", "anchor", "D", "false", 100),
        ("amend", "2018-01-01", "anchor", "D/A", "true", 900),
        ("zero", "2018-02-01", "zero", "D", "false", 0),
        ("purged", "2019-01-01", "purged", "D", "false", 200),
        ("val", "2020-06-01", "val", "D", "false", 300),
        ("multi_a", "2023-01-01", "multi_a", "D", "false", 400),
        ("multi_b", "2023-01-01", "multi_b", "D", "false", 500),
        ("holdout", "2024-01-01", "holdout", "D", "false", 600),
    ]
    rows = []
    for accession, date, file, submission, amend, sold in cases:
        row = dict.fromkeys(builder.REQUIRED, "")
        row.update(ACCESSIONNUMBER=accession, CIK="123", FILE_NUM=file, SUBMISSIONTYPE=submission,
                   ISAMENDMENT=amend, ISEQUITYTYPE="true", INDUSTRYGROUPTYPE="Technology",
                   ISBUSINESSCOMBINATIONTRANS="false", SALE_DATE=date, TOTALAMOUNTSOLD=str(sold))
        row["FILING_DATE"] = pd.Timestamp(date)
        rows.append(row)
    return pd.DataFrame(rows)


class TestPreprocessing(unittest.TestCase):
    def test_calendar_purge_strict_at_both_boundaries(self):
        config = load_config()
        days = pd.Series(pd.to_datetime(["2017-12-31", "2018-01-01", "2020-01-01",
                                        "2021-12-31", "2022-01-01", "2024-01-01"]))
        actual = split_rows(days, config, pd.Timestamp("2026-09-29"))
        self.assertEqual(list(actual), ["train", "purge_before_validation", "validation",
                                        "validation", "purge_before_test", "test"])
        with self.assertRaises(ValueError):
            split_rows(days, config, pd.Timestamp("2025-12-31"))

    def test_builder_history_ignores_future_same_day_and_amendments(self):
        raw = sec_events()
        start, end = pd.Timestamp("2016-01-01"), pd.Timestamp("2026-09-29")
        windows = [(pd.Timestamp("2017-01-01"), pd.Timestamp("2018-01-01")),
                   (pd.Timestamp("2020-01-01"), pd.Timestamp("2022-01-01"))]
        result, _, _ = builder.build(raw, start, end, history_years=1, label_windows=windows)
        result = result.set_index("accession_number")
        self.assertEqual(list(result.index), ["anchor", "purged", "val", "holdout"])
        self.assertEqual(result.at["anchor", builder.TARGET], 1)  # Exactly 24 calendar months.
        self.assertEqual(result.at["val", builder.TARGET], 0)
        self.assertTrue(pd.isna(result.at["holdout", builder.TARGET]))
        self.assertTrue(pd.isna(result.at["purged", builder.TARGET]))
        self.assertEqual(result.at["val", "previous_round_count"], 3)
        self.assertEqual(result.at["val", "previous_reported_funding"], 310)
        self.assertEqual(result.at["val", "previous_single_round_amount"], 200)
        self.assertEqual(result.at["holdout", "previous_reported_funding"], 1510)
        self.assertTrue(pd.isna(result.at["holdout", "previous_single_round_amount"]))
        self.assertTrue(pd.isna(result.at["holdout", "funding_growth_rate"]))
        cutoff = pd.Timestamp("2020-06-01")
        prefix, _, _ = builder.build(raw.loc[raw.FILING_DATE.le(cutoff)], start, end, history_years=1,
                                     label_windows=windows)
        pd.testing.assert_series_equal(result.loc["val", list(HISTORY)],
                                       prefix.set_index("accession_number").loc["val", list(HISTORY)])

    def test_invalid_investor_counts_and_structural_history(self):
        raw = sample_features()
        clean, audit = clean_frame(raw, history=True)
        self.assertEqual(clean.at[0, "has_previous_funding"], 0)
        self.assertEqual(clean.at[0, "days_since_last_round"], 0)
        self.assertEqual(clean.at[0, "days_since_last_round_unknown"], 0)
        self.assertEqual(clean.at[2, "previous_day_ambiguous"], 1)
        self.assertEqual(clean.at[2, "funding_growth_rate_unknown"], 0)
        self.assertAlmostEqual(clean.at[1, "funding_growth_rate"], -0.4)
        self.assertTrue(pd.isna(clean.at[2, "nonaccredited_investor_count"]))
        self.assertEqual(clean.at[2, "nonaccredited_investor_share_unknown"], 1)
        self.assertEqual(clean.at[2, "average_investment"], 0)
        self.assertTrue(pd.isna(clean.at[2, "company_age"]))
        self.assertEqual(audit["infinite_to_missing:company_age"], 1)
        self.assertTrue(np.isinf(raw.at[2, "company_age"]))

    def test_investor_disclosure_can_allow_future_nonaccredited_sales(self):
        data = sample_features().iloc[:2].copy()
        data["has_nonaccredited_investors"] = [1, 0]
        data["nonaccredited_investor_count"] = [0, 2]
        clean, _ = clean_frame(data, history=True)
        self.assertEqual(clean.at[0, "has_nonaccredited_investors"], 1)
        self.assertEqual(clean.at[0, "nonaccredited_investor_count"], 0)
        self.assertEqual(clean.at[0, "investor_counts_inconsistent"], 0)
        self.assertTrue(pd.isna(clean.at[1, "has_nonaccredited_investors"]))
        self.assertTrue(pd.isna(clean.at[1, "nonaccredited_investor_count"]))

    def test_load_model_data_keeps_reserved_targets_out_of_labels(self):
        frame = sample_features()
        frame["accession_number"] = [f"file-{i}" for i in range(len(frame))]
        frame["file_number"] = frame.accession_number
        frame["cik"] = "123"
        frame["filing_date"] = ["2017-01-01", "2019-01-01", "2020-01-01", "2022-01-01", "2024-01-01"]
        frame["target_24m"] = [1, "sealed", 0, "sealed", "sealed"]
        config = load_config()
        config["expected_rows"] = dict.fromkeys(config["expected_rows"], 1)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "data.csv"
            frame.to_csv(path, index=False)
            features, metadata, labels = load_model_data(path, config, pd.Timestamp("2026-09-29"))
        self.assertEqual(labels.to_dict(), {0: 1, 2: 0})
        self.assertEqual(metadata.loc[4, "split"], "test")
        self.assertNotIn("target_24m", features)

    def test_unknown_rare_missing_and_refusal_are_distinct(self):
        data = sample_features()
        encoder = FundingCategories(min_count=2).fit(data.iloc[:3][["industry", "revenue_range"]])
        encoded = encoder._encode_levels(data[["industry", "revenue_range"]])
        self.assertEqual(encoded.industry.tolist(),
                         ["known", "known", FundingCategories.RARE, FundingCategories.UNKNOWN, FundingCategories.MISSING])
        self.assertEqual(encoded.revenue_range.iloc[:2].tolist(), [FundingCategories.REFUSED, FundingCategories.MISSING])
        self.assertEqual(encoder.transform(data[["industry", "revenue_range"]]).shape[0], len(data))

    def test_train_only_fit_and_clone_dimensions(self):
        data = sample_features()
        model = make_preprocessor("full", "linear", min_count=2).fit(data.iloc[:3])
        numeric = model.named_steps["encode"].named_transformers_["numeric"]
        columns = model.named_steps["encode"].transformers_[0][2]
        median = numeric.named_steps["impute"].statistics_[columns.index("company_age")]
        self.assertEqual(median, 20)
        train = model.transform(data.iloc[:3])
        validation = model.transform(data.iloc[3:])
        self.assertEqual(train.shape[1], validation.shape[1])
        self.assertTrue(np.isfinite(validation.data).all())
        self.assertEqual(numeric.named_steps["impute"].statistics_[columns.index("company_age")], 20)
        fresh = clone(model)
        self.assertFalse(hasattr(fresh.named_steps["features"], "plan_"))

    def test_configurations_and_forbidden_fields(self):
        raw = sample_features()
        tree = make_preprocessor("no_history", "tree", include_filing_year=False, min_count=2)
        tree.fit(raw.drop(columns=list(HISTORY)))
        names = tree.get_feature_names_out()
        self.assertFalse(any("previous" in name or "growth" in name or "filing_year" in name for name in names))
        self.assertNotIn("scale", tree.named_steps["encode"].named_transformers_["numeric"].named_steps)
        self.assertNotIn("commission_share", feature_plan("reduced", "linear"))
        with self.assertRaises(ValueError):
            clone(tree).fit(raw.assign(target_24m=1))
        with self.assertRaises(ValueError):
            clone(tree).fit(raw.assign(cik="123"))

    def test_raw_values_and_logs_are_exclusive(self):
        linear = feature_plan("full", "linear")
        tree = feature_plan("full", "tree")
        self.assertIn("log_previous_reported_funding", linear)
        self.assertNotIn("previous_reported_funding", linear)
        self.assertIn("previous_reported_funding", tree)
        self.assertNotIn("log_previous_reported_funding", tree)


if __name__ == "__main__":
    unittest.main()
