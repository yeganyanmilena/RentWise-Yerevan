import unittest

from rentwise.market_reference import BUNDLED_CSV, load_reference, parse_csv


class MarketReferenceTests(unittest.TestCase):
    def test_bundled_data(self):
        d = load_reference(fetch=False)
        self.assertEqual(d.mode, "bundled")
        self.assertEqual(d.month, "2026-11")
        self.assertGreater(len(d.records), 40)
        kentron = next(x for x in d.records if x["district"] == "kentron" and x["rooms"] == "2")
        self.assertEqual(kentron["median_rent_usd_month"], 1258.0)
        self.assertTrue(any(x["median_rent_usd_month"] is None for x in d.records))

    def test_successful_publisher_fetch(self):
        csv = BUNDLED_CSV.read_text(encoding="utf-8-sig").replace("2026-11", "2026-12")
        result = load_reference(fetcher=lambda: csv)
        self.assertEqual(result.mode, "publisher")
        self.assertEqual(result.month, "2026-12")

    def test_fallback(self):
        def fail():
            raise OSError("offline")
        d = load_reference(fetcher=fail)
        self.assertEqual(d.mode, "bundled")
        self.assertEqual(d.month, "2026-11")

    def test_bad_schema_fallback(self):
        d = load_reference(fetcher=lambda: "<html>Service unavailable</html>")
        self.assertEqual(d.mode, "bundled")

    def test_invalid_price_rejected(self):
        with self.assertRaises(ValueError):
            parse_csv("district,district_en,month,rooms,median_rent_usd_month\nkentron,Kentron,2026-11,2,-12")

    def test_duplicate_rejected(self):
        line = "kentron,Kentron,2026-11,2,1258"
        with self.assertRaises(ValueError):
            parse_csv("district,district_en,month,rooms,median_rent_usd_month\n" + line + "\n" + line)
