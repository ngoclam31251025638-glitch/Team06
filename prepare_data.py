"""Chuyển file Excel (dạng dài) sang CSV dạng rộng: cột 'date' + 30 cột mã.
Chạy:  python prepare_data.py <duong_dan_xlsx>
"""
import sys
import pandas as pd

SRC = sys.argv[1] if len(sys.argv) > 1 else "VN30_30_ma_da_chuan_hoa_v2.xlsx"

df = pd.read_excel(SRC)
df = df.rename(columns={"Mã chứng khoán": "ticker", "Ngày": "date", "Lần cuối": "close"})
wide = df.pivot(index="date", columns="ticker", values="close").sort_index()
wide.index = wide.index.strftime("%Y-%m-%d")
wide.index.name = "date"
wide.to_csv("data/prices_vn30.csv")
print("prices_vn30.csv:", wide.shape, wide.index.min(), "->", wide.index.max())

# Phân ngành theo ICB cấp 1, đối chiếu StockBiz (stockbiz.vn/thi-truong/co-phieu, 16/12/2026), gộp 8 nhóm
SECTORS = {
    "Ngân hàng": "ACB BID CTG HDB LPB MBB SHB SSB STB TCB VCB VIB VPB",
    "Chứng khoán": "SSI TCX",
    "Bất động sản": "VHM VIC VRE",
    "Dầu khí": "BSR GAS",
    "Vật liệu cơ bản": "HPG GVR",
    "Tiêu dùng - Bán lẻ": "VNM MSN MCH SAB MWG",
    "Công nghệ": "FPT",
    "Du lịch - Vận tải": "VJC VPL",
}
rows = [(t, s) for s, ts in SECTORS.items() for t in ts.split()]
sec = pd.DataFrame(rows, columns=["ticker", "sector"]).sort_values("ticker")
assert set(sec.ticker) == set(wide.columns), set(wide.columns) ^ set(sec.ticker)
sec.to_csv("data/sectors.csv", index=False)
print("sectors.csv:", sec.sector.value_counts().to_dict())
