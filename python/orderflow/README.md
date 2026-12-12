# Live order-flow chart

A volume profile (POC, value area, high/low-volume nodes) and absorption markers, built from every individual Bitcoin trade. Data comes from Binance's free public trades endpoint, so it needs no account or API key.

![Snapshot](btc_orderflow_snapshot.png)

```bash
pip install -r requirements.txt
python orderflow_live.py                          # live BTCUSDT window
python orderflow_live.py --replay 30 --speed 60   # replay the last 30 minutes
python orderflow_live.py --png chart.png          # save one snapshot
python -m pytest test_orderflow.py                # 6 tests, including a no-look-ahead check
```

Absorption markers describe what just happened. They are not trading signals.
