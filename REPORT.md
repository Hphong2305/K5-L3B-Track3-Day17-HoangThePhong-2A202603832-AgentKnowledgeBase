# Báo cáo Benchmark: Flat RAG, Agentic RAG, Compiled Wiki & GraphRAG

- **Họ và tên:** Hoàng Thế Phong
- **MSSV:** *2A202603832*
- **Cấu hình mô hình:** `LLM_PROVIDER=openai` (Gemini OpenAI-compatible) · `MODEL_STRONG=gemini-3.1-flash-lite` *(lưu ý: 4 câu cuối của `hybrid` gồm `q22–q25` chạy qua `gemini-3.5-flash-lite` do chạm giới hạn RPD)* · `MODEL_FAST=gemini-3.5-flash-lite`

---

## Mục 0 — Đọc repo

1. **Tính công bằng của benchmark & tổng hợp token đa luồng:** Mọi hệ thống đều gọi chung `llm.chat()`, `generate()`, `ANSWER_SYSTEM` với cùng `MODEL_STRONG` và `max_tokens` — chỉ khác phần `context` đầu vào. Trong `kb/llm.py`, mỗi thread giữ bộ đếm riêng thông qua `threading.local()` (`_local.usage`); khi chạy song song bằng `imap()` hoặc `pmap()`, thống kê của thread con được gộp (`_merge()`) vào luồng chính dưới `_lock` để tính đủ token, chi phí và độ trễ.
2. **Metadata trang trong `data/raw/` & vai trò các trường liên kết:** Mỗi trang có 7 trường metadata: `url`, `title`, `section`, `prev`, `next`, `links`, `symbols`. Trong đó `links` và `next` dùng cho `tool_follow_links` (Part 3) cũng như tạo cạnh `LINKS_TO` và `NEXT` (Part 5); `symbols` tạo node `Symbol` / `Object` (tách tiền tố trước dấu `.`) và cạnh `MENTIONS` / `MEMBER_OF`.
3. **Các loại câu hỏi trong `data/questions.json` (25 câu):** Gồm `single_hop` (13), `multi_hop` (4), `cross_component` (3), `aggregation` (2), `unanswerable` (2), và `conflict` (1). *Dự đoán ban đầu:* `flat` RAG sẽ xử lý tốt `single_hop`, nhưng dễ hụt ở `conflict` (thiếu ngữ cảnh đối chiếu đa trang), `multi_hop` (cần nối nhiều bước/trang), và `cross_component` (cần ghép tương tác giữa hai tính năng/thành phần).

---

## Mục 1 — Khám phá corpus

| Section | Số trang | Section | Số trang |
|---|---:|---|---:|
| `timeline-js` | 24 | `best-practices` | 7 |
| `timeline-react` | 21 | `integrations` | 6 |
| `examples` | 13 | `about` | 5 |
| `features` | 12 | `graph-nexus` | 3 |
| `installing` | 10 | `site` | 1 |
| `basics` | 8 | **Tổng cộng** | **110** |

- **Độ dài trang:** Dài nhất là `graph-nexus-timeline-js-api` (41,246 ký tự); ngắn nhất là `examples-teammessages` (105 ký tự).
- **Gần trùng lặp (Jaccard shingle 5 từ ≥ 0.5):** 17 cặp (16 cặp khác section giữa `timeline-js` ↔ `timeline-react`, 1 cặp cùng section `installing`).
- **Top symbols:** `Chart.load` (12 trang), `Chart.layout` (10 trang), `Chart.foreground` (8 trang)...

**Nhận xét về chunk-level retrieval:** Hai nhánh `timeline-js` và `timeline-react` có nhiều nội dung gần trùng nhau và chiếm gần 40% corpus, dễ làm loãng kết quả tìm kiếm nếu không phân biệt ngữ cảnh. Độ dài trang chênh lệch rất lớn (từ 105 đến hơn 41k ký tự) khiến chunk cố định dễ cắt đứt mạch tài liệu dài hoặc gom quá ít ngữ cảnh ở trang ngắn. Ngoài ra, thông tin về một API hay tính năng thường rải rác ở nhiều trang/section khác nhau nên truy xuất đơn lượt dễ bỏ sót ràng buộc liên trang.

---

## Mục 2 — Chunking, BM25, flat RAG

| Câu hỏi | Loại | `fixed` recall | `heading` recall | Ghi chú |
|---|---|---:|---:|---|
| `q01` (WebGL support) | `single_hop` | 1/1 (100%) | 1/1 (100%) | `heading` đưa đúng section lên hạng #1 |
| `q09` | `cross_component` | 1/2 (50%) | 1/2 (50%) | Thiếu 1 trang thành phần liên quan |
| `q10` | `cross_component` | 1/2 (50%) | 1/2 (50%) | Cần ghép tương tác giữa hai thành phần |
| `q11` (PDF export dependency) | `conflict` | 2/3 (67%) | **3/3 (100%)** | Câu duy nhất tăng recall rõ rệt nhờ giữ đủ ngữ cảnh section |
| `q18` | `multi_hop` | 1/2 (50%) | 1/2 (50%) | Cần nối thông tin qua nhiều bước/trang |
| **Trung bình 23 câu có gold** | — | **0.920** | **0.935** | `heading` nhỉnh hơn `+0.015` |

**Giải thích:** Tiền tố breadcrumb (`Title > H2 > H3`) gắn lại ngữ cảnh trang và mục cha cho từng chunk nhỏ sau khi tách, giúp BM25 xếp hạng đúng section cho các truy vấn kỹ thuật như `q01`. Song song đó, bộ `tokenize()` tách tên gọi có dấu chấm và `camelCase` (`GraphNexus.webGLSupport` → `graphnexus`, `webglsupport`, `web`, `gl`, `support`), thu hẹp khoảng cách giữa câu hỏi ngôn ngữ tự nhiên và tên symbol/API trong tài liệu.

---

## Mục 3 — Agentic loop

| Câu hỏi | Số bước | Chuỗi hành động (`action(arg)`) | Lý do dừng & kết quả |
|---|---:|---|---|
| `q10` | 1 | `answer()` | Dừng ngay ở bước 1 vì `judge` đánh giá `sufficient=True`. |
| `q07` | 2 | `open_page(graph-nexus-features-graph-centrality)` → `answer()` | Mở trang trọng tâm để đọc đầy đủ rồi dừng với `sufficient=True`. |
| `q24` | 2 | `search(commercial license cost pricing per developer seat)` → `search(commercial license pricing cost per developer seat)` | Dừng vì bị kẹt (không có chunk mới, `sufficient=False`), trả đúng câu từ chối chuẩn. |

**So sánh chi phí với `flat`:** Theo `out/benchmark.md`, `agentic` tốn trung bình `2.1` LLM calls/câu (`1,759` in / `96` out tokens, độ trễ `12.29s`) so với `flat` ở mức `1.0` call/câu (`1,051` in / `68` out tokens, độ trễ `10.01s`). Tuy nhiên, chi phí trung bình mỗi câu gần như tương đương nhau (`$0.0020`) vì các bước điều phối của `judge` sử dụng tầng `fast` rẻ hơn.

---

## Mục 4 — Compiled wiki

- **Mâu thuẫn PDF export trong `data/wiki/export.md`:**
  > **PDF Dependencies:** One page states the PDF writer "has no dependencies and needs nothing extra" [graph-nexus-features-pdf-export], while another page states that PDF export "requires importing PDFKit and optionally SVG-to-PDFKit as third-party plugins" [graph-nexus-about-security].

  Khi kiểm tra đối chiếu với 2 trang gốc trong `data/raw/`, đúng là trang `pdf-export` ghi *"None. The PDF writer is built into Nexus..."* còn trang `about-security` ghi yêu cầu `PDFKit` / `SVG-to-PDFKit`. Dù mô hình đã phát hiện đúng mâu thuẫn này, dòng viết không dùng tiền tố `CONFLICT:` mà bộ lọc lint tìm kiếm nên `data/wiki/_lint.md` gom 5 dòng khác và bỏ sót mục PDF.
- **Chi phí index wiki (`out/index_costs.json`):** `122` calls, `174,518` input tokens / `30,919` output tokens, tổng chi phí **`$0.2741`**.

---

## Mục 5 — Knowledge graph

| Thành phần / Lớp | Số lượng | Chi tiết |
|---|---:|---|
| **Nodes** | **797** | Gồm `Page`, `Section`, `Symbol`, `Object`, và các thực thể trích xuất (`Entity`) |
| **Edges — `deterministic`** | **1,242** | `IN_SECTION`, `NEXT`, `LINKS_TO`, `MENTIONS`, `MEMBER_OF` |
| **Edges — `llm`** | **617** | Quan hệ thuộc `RELATIONS` kèm trích dẫn `evidence` khớp trang |
| **Edges — `derived`** | **1,365** | `MENTIONED_IN` và `RELATED` (2 chiều theo số thực thể/symbol chung) |
| **Tổng Edges** | **3,224** | — |

- **Tỷ lệ lọc triple (trên 625 triple thô):** Loại `0.3%` (2 triple) do sai ontology, loại `1.0%` (6 triple) do không khớp `evidence_ok`, giữ lại **`98.7%` (617 triple)**.
- **Ví dụ thực tế:**
  - *3 triple hữu ích:*
    1. `PDF chart export -[REQUIRES]-> PDFKit [graph-nexus-about-security]`
    2. `map mode -[INCOMPATIBLE_WITH]-> 3D view [graph-nexus-features-3d-view]`
    3. `centrality metrics -[IGNORES]-> Self Links [graph-nexus-features-self-links]`
  - *1 triple sai lọt lưới:* Cạnh dạng `3D view -[IGNORES]-> map mode` (hoặc chiều quan hệ đảo ngược so với ý nghĩa thực tế của tính năng) vẫn vượt qua kiểm tra tự động vì đoạn `evidence` có tồn tại trên trang và `IGNORES` là quan hệ hợp lệ trong ontology.

---

## Mục 6 — GraphRAG

- **Phân tích `q11`:** Trong `q11`, `graph` chỉ đưa được **1/3** trang gold (`graph-nexus-features-pdf-export`) vào top-6 vì quá trình lan truyền seed từ các node quá rộng/chung (`ent:nexus`, `ent:library`) kéo theo nhiều trang `installing-*` chiếm chỗ; ngược lại, `flat` lấy đủ **3/3** trang gold trong top-6.
- **Tác động khi bỏ hub cut-off (`HUB_DEGREE`):** Khi bỏ giới hạn cắt qua node bậc cao, đồ thị con mở rộng từ **178 nodes / 494 edges** lên **319 nodes / 1,008 edges** (gần gấp đôi số node và hơn 2 lần số cạnh). Phần mở rộng thêm chủ yếu làm tăng nhiễu ngữ cảnh mà không cải thiện số trang gold trong top-6.

---

## Mục 7 — Benchmark & Phân tích

| system | accuracy | gold-page recall | latency (s) | LLM calls | tokens in / out | cost / q (USD) | errors |
|---|---|---|---|---|---|---|---|
| closed_book | 48% | 0% | 7.35 | 1.0 | 41 / 99 | 0.0010 | 0 |
| flat | 94% | 93% | 10.01 | 1.0 | 1051 / 68 | 0.0020 | 0 |
| agentic | 94% | 92% | 12.29 | 2.1 | 1759 / 96 | 0.0020 | 0 |
| wiki | 60% | 91% | 6.68 | 1.0 | 1232 / 50 | 0.0020 | 0 |
| graph | 88% | 78% | 15.42 | 1.0 | 2468 / 61 | 0.0037 | 0 |
| hybrid | 92% | 96% | 8.83 | 1.0 | 2675 / 60 | 0.0039 | 0 |

1. **Hệ thống thắng theo từng nhóm câu hỏi:** `flat` và `agentic` cùng dẫn đầu tổng thể (**94%**), giữ phong độ cao ở `single_hop` (**96%**), `multi_hop` (**100%**), và `cross_component` (**100%**). `wiki` là hệ thống duy nhất giải quyết trọn vẹn câu `conflict` `q11` (**100%**) nhờ tổng hợp đa nguồn, nhưng hụt mạnh ở `single_hop` (**50%**) do mất chi tiết đặc thù khi nén thành bài tổng quan. `hybrid` đạt recall cao nhất (**96%**) và accuracy **92%**.
2. **Recall và accuracy:** Recall cao không đồng nghĩa với điểm tuyệt đối. `wiki` có recall **91%** nhưng accuracy chỉ **60%** (ví dụ ở `q10`, `q04`, `q12`) vì bài tổng hợp lược bỏ chi tiết hoặc tham số cụ thể; tương tự, `flat` đạt `recall=1.0` ở `q11` (đủ 3 trang gold) nhưng chỉ được `0.5` vì câu trả lời nghiêng hẳn về một phía thay vì nêu rõ mâu thuẫn, và ở `q07` (`recall=1.0`) nhưng thiếu chi tiết như `betweenness`.
3. **Điểm hòa vốn chi phí:** Đặt phần tiết kiệm chi phí mỗi câu so với `flat` là $\Delta c = c_{\text{flat}} - c_{\text{sys}}$, chỉ khi $\Delta c > 0$ mới hòa vốn sau $N^* = C_{\text{index}} / \Delta c$ câu hỏi (với $C_{\text{index}}$ là chi phí xây chỉ mục một lần). Với `wiki` ($C_{\text{index}} = \$0.2741$, $\Delta c = \$0.0000$) và `graph` ($C_{\text{index}} = \$0.5651$, $\Delta c = -\$0.0017 < 0$), cả hai đều không hòa vốn về chi phí token truy vấn so với `flat`.
4. **Kiểm tra tay 5 mẫu (`flat|q07`, `flat|q11`, `wiki|q11`, `wiki|q10`, `graph|q18`) & thiên lệch judge:** Đối chiếu tay 5 mẫu này, mức độ đồng thuận của người chấm với judge là **4/5**; điểm không đồng thuận rơi vào `flat|q11` (judge chấm `0.5` do câu trả lời thiên lệch một phía, trong khi đối chiếu chi tiết các ý có thể cân nhắc mức đánh giá sát hơn với phần nêu ràng buộc/điều kiện). Khi judge dùng chung model với generator, dễ phát sinh thiên lệch tự ưu tiên văn phong quen thuộc và độ dài/độ chi tiết của câu trả lời (Zheng et al., 2023; Panickssery et al., 2024).
5. **Khoảng tin cậy bootstrap 95% & hạn chế:** Các khoảng tin cậy bootstrap 95% cho thấy `flat` vượt trội có ý nghĩa thống kê so với `closed_book` (`[+32.0pp, +60.0pp]`) và `wiki` (`[+18.0pp, +50.0pp]`), trong khi khoảng so với `graph` (`[0.0pp, +12.0pp]`) và `hybrid` (`[-4.0pp, +8.0pp]`) đều chạm hoặc chứa `0` nên chưa đủ bằng chứng thống kê với `n = 25`. Các hạn chế chính gồm: cỡ mẫu nhỏ (`n = 25`), mỗi cấu hình chỉ chạy 1 lượt, judge dùng cùng model với generator, 4 câu cuối của `hybrid` (`q22–q25`) chuyển sang `gemini-3.5-flash-lite` do `gemini-3.1-flash-lite` chạm RPD, và `PRICE_*` trong `.env` là bảng giá cấu hình tham khảo.

---

## Mục 8 — Khuyến nghị

Với bộ tài liệu SDK quy mô vừa (~110 trang) và câu hỏi tập trung vào API, hành vi cấu hình và chi tiết kỹ thuật cụ thể, lựa chọn hiệu quả nhất là **`flat` RAG dùng `heading` chunking + BM25** vì đạt độ chính xác cao nhất (**94%**) với chi phí thấp (**$0.0020/câu**) và không tốn chi phí xây chỉ mục lớn như `wiki` (**$0.2741**) hay `graph` (**$0.5651**). Chỉ nên dùng **`hybrid`** khi ưu tiên tối đa recall (**96%**) cho các truy vấn liên kết phức tạp, hoặc dùng **`wiki`** như một bước kiểm tra/tổng hợp tài liệu ngoại tuyến để phát hiện mâu thuẫn giữa các trang thay vì làm kênh hỏi-đáp chính.
