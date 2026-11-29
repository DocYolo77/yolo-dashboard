from unittest import TestCase,main
from unittest.mock import patch
from types import SimpleNamespace
import pandas as pd
from scripts.refresh_market_context import refresh


class ContextRefreshTests(TestCase):
    def test_each_market_keeps_its_session_date_and_failures_have_no_stale_price(self):
        def ticker(symbol):
            def history(**kwargs):
                if symbol=='BAD':raise ValueError('Source unavailable')
                days=['2025-10-01','2026-01-02','2026-11-27']+(['2026-11-29'] if symbol=='BTC-USD' else [])
                prices=[1000.,100.,110.]+([120.] if symbol=='BTC-USD' else [])
                return pd.DataFrame({'Close':prices},index=pd.to_datetime(days,utc=True))
            return SimpleNamespace(history=history)
        with patch('scripts.refresh_market_context.TICKERS',{'global':{'OK':'Index','BAD':'Missing'},'crypto':{'BTC-USD':'Bitcoin'}}),patch('scripts.refresh_market_context.yf.Ticker',side_effect=ticker):
            result=refresh('2026-11-29')
        index,missing=result['global'];crypto=result['crypto'][0]
        self.assertEqual(index['as_of_date'],'2026-11-27');self.assertFalse(index['provisional'])
        self.assertEqual(index['hi52w_pct'],0)  # The older warmup peak must not become a 52W high.
        self.assertEqual(index['ytd_pct'],10.)
        self.assertEqual(crypto['as_of_date'],'2026-11-29');self.assertTrue(crypto['provisional'])
        self.assertIsNone(missing['price']);self.assertIsNone(missing['as_of_date'])
        self.assertEqual(result['meta']['failures'][0]['symbol'],'BAD')


if __name__=='__main__':main()
