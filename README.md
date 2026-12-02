# NDXBots

NDXBots 讓你在自己的電腦上測試一套納斯達克 100 選股策略。它用富途 OpenD 的歷史行情重播交易，讓你看到同一筆錢按策略買賣，或一直持有 QQQ（追蹤納斯達克 100 的 ETF），各自會怎樣變化。

## 它怎樣做決定？

假設今天是星期二，剛收市。跟著一筆模擬交易走一次，就能看懂整個流程。

1. **讀行情。** 程式把每隻股票的每日價格和成交量存到本機。另外準備每五分鐘的價格，留待模擬成交時使用。[行情模組](src/ndxbots/data)
2. **選股票。** 假設兩隻股票最近 21 個交易日都升了 10%，一隻穩步上升，另一隻大上大落。其他條件相同時，第一隻的看升評分較高。預設評分有 60% 看趨勢，40% 看這段路走得有多一致。看升和看跌的候選合計最多 8 隻。[選股評分](src/ndxbots/strategy/scores.py)
3. **決定放多少錢。** 策略先看手上已有甚麼，再決定要保留、換走或加入哪些股票，同時最多持有 2 隻。它也看有多少股票一起上升、QQQ 的走勢如何，據此調整整個組合投入的金額。一般在星期二和星期五收市後考慮換股，每天都會檢查是否需要退出或減倉。[市場狀態與倉位](src/ndxbots/regime)
4. **下一個交易日才模擬成交。** 例如，星期二收市後決定買入，星期三以相同價格開市。按這套規則，回測會在星期三美東時間 10:00，用分配給這隻股票的可用預算模擬買入。帳本記下成交價、成本和剩餘現金，再算出每天的帳戶價值。[回測帳本](src/ndxbots/backtest)

## 一次回測的結果

2024-08-13 至 2026-09-18，共 527 個交易日。兩邊都由 **20,000 美元**起步。NDXBots 每次買入或賣出計入 0.1% 成本，QQQ 按同期前復權收市價換算。

| 指標 | NDXBots 策略 | 同期持有 QQQ |
| --- | ---: | ---: |
| 期末帳戶價值 | $54,384.46 | $31,563.88 |
| 累計回報 | +171.92% | +57.82% |
| 最大回撤 | −37.48% | −22.77% |

![兩個帳戶由 20,000 美元起步的逐日淨值曲線，NDXBots 的期末價值較高，期間從高位跌得也較深。](docs/research/winter-backtest.png)

策略跌得最深的一段，是從 2024 年 12 月 6 日的高位到 2025 年 4 月 8 日的低位。高位時帳戶裡的每 100 美元，到低位只剩約 62.52 美元。這就是表中的「最大回撤」。

這是 Winter 基於 NDXBots `8d3460b` 的歷史回放，沿用策略原來的倉位。Winter 在現金或持倉名額不足時會縮小或拒絕交易，並繼續回測。本倉庫的回測指令採用較嚴格的成交檢查。部分日期曾用於策略研究，模擬亦未計借券費、融資利息或稅項。[對應的 NDXBots 版本](https://github.com/xuj96058-bit/ndxbots/tree/8d3460b3f4367da6aeed681328be161c69ed9418)

## 在本機執行

需要 Python 3.10 或以上版本、已登入的富途 OpenD，以及美股歷史行情權限。在專案根目錄開啟 PowerShell，依次執行以下命令。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e . tzdata

python -m ndxbots.data.check
python -m ndxbots.data.ingest
python -m ndxbots.factors.compute
python -m ndxbots.regime
python -m ndxbots.data.intraday
python -m ndxbots.strategy.build
python -m ndxbots.backtest
```

回測日期、本金和交易成本可在 `config.yaml` 設定。完成後可在 `data/backtest/equity.csv` 查看逐日淨值，在 `data/backtest/fills.csv` 查看每筆模擬成交。行情、帳戶資料及 `.env` 請保留在本機。[查看設定檔](config.yaml)

要接富途模擬帳戶，可使用預設只作預覽的 `ndxbots.paper`。手動下單另有獨立入口。[模擬盤部署說明](docs/paper-deployment.md) · [手動下單工具](order.py)

完整版查詢可電郵至 [xuj96058@gmail.com](mailto:xuj96058@gmail.com)。
