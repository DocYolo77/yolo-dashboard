from unittest import TestCase,main
from unittest.mock import patch
from types import SimpleNamespace
import pandas as pd
from scripts.refresh_market_context import refresh


class ContextRefreshTests(TestCase):
    def test_vix_uses_closed_us_session_while_crypto_keeps_current_day(self):
        csv='DATE,CLOSE\n12/07/2026,23.26\n12/08/2026,21.83\n12/09/2026,99.00\n'
        def ticker(symbol):
            return SimpleNamespace(history=lambda **kwargs:pd.DataFrame({'Close':[100.,110.]},index=pd.to_datetime(['2026-12-08','2026-12-09'],utc=True)))
        response=SimpleNamespace(text=csv,raise_for_status=lambda:None)
        with patch('scripts.refresh_market_context.TICKERS',{'vix':{'^VIX':'VIX'},'crypto':{'BTC-USD':'Bitcoin'}}), \
             patch('scripts.refresh_market_context.requests.get',return_value=response), \
             patch('scripts.refresh_market_context.yf.Ticker',side_effect=ticker):
            result=refresh('2026-12-09',us_session='2026-12-08')
        self.assertEqual(result['vix'][0]['price'],21.83)
        self.assertEqual(result['vix'][0]['as_of_date'],'2026-12-08')
        self.assertEqual(result['vix'][0]['source'],'Cboe')
        self.assertFalse(result['vix'][0]['provisional'])
        self.assertEqual(result['crypto'][0]['as_of_date'],'2026-12-09')

    def test_yahoo_vix_fallback_is_also_bounded_by_us_session(self):
        calls=[]
        def history(**kwargs):
            calls.append(kwargs)
            return pd.DataFrame({'Close':[23.26,21.83,99.]},index=pd.to_datetime(['2026-12-07','2026-12-08','2026-12-09'],utc=True))
        with patch('scripts.refresh_market_context.TICKERS',{'vix':{'^VIX':'VIX'}}), \
             patch('scripts.refresh_market_context.vix_history',side_effect=ValueError('not ready')), \
             patch('scripts.refresh_market_context.yf.Ticker',return_value=SimpleNamespace(history=history)):
            result=refresh('2026-12-09',us_session='2026-12-08')
        self.assertEqual(calls[0]['end'],'2026-12-09')
        self.assertEqual(result['vix'][0]['price'],21.83)
        self.assertEqual(result['vix'][0]['as_of_date'],'2026-12-08')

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
