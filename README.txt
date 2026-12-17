python prepare_data.py <file xlsx>   # tạo data/prices_vn30.csv và data/sectors.csv
python mst_vn30.py                   # kiểm tra Kruskal / Prim / PrimDense trên ví dụ 5 mã (3 dòng OK)
python tests.py                      # 8 kiểm thử đơn vị (unittest)
python explain_trace.py              # ghi bảng từng bước Union-Find / Min-Heap
python run_experiment.py             # chạy MT1-MT3, ghi results/ và figures/
Thư viện: pandas numpy scipy matplotlib networkx openpyxl
