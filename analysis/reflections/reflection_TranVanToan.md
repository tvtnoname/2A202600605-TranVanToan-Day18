# Individual Reflection — Lab 18

**Tên:** Trần Văn Toàn  
**Module phụ trách:** M1 + M2 + M3 + M4 + M5 (toàn bộ pipeline)

---

## 1. Đóng góp kỹ thuật

- Module đã implement: M1 (hierarchical + semantic chunking), M2 (BM25 + Dense hybrid search với Qdrant), M3 (CrossEncoder reranker với flashrank), M4 (RAGAS evaluation 4 metrics), M5 (LLM enrichment per chunk)
- Các hàm/class chính đã viết: `chunk_hierarchical`, `HybridSearch`, `CrossEncoderReranker`, `evaluate_ragas`, `enrich_chunks`, `build_pipeline`, `evaluate_pipeline`
- Số tests pass: 22/22 (M1: 8, M2: 5, M3: 5, M4: 4)

## 2. Kiến thức học được

- Khái niệm mới nhất: Hierarchical chunking — parent chunk giữ context rộng, child chunk dùng để embed/search, trả về parent khi answer. Giải quyết trade-off giữa precision (chunk nhỏ) và context (chunk lớn).
- Điều bất ngờ nhất: Basic baseline lại có faithfulness cao hơn production pipeline. Việc enrich chunk qua LLM (M5) tuy tăng semantic richness nhưng làm loãng các con số và thuật ngữ cụ thể — khiến LLM generation hallucinate nhiều hơn.
- Kết nối với bài giảng: Slide về "RAG failure modes" — context_recall thấp do chunking, faithfulness thấp do prompt không chặt. Thực tế thấy rõ: enrichment tradeoff giữa recall và faithfulness.

## 3. Khó khăn & Cách giải quyết

- Khó khăn lớn nhất: RAGAS bị treo (hung) do asyncio event loop conflict — tiến trình chạy 11 phút ở 0% không có tiến triển, tất cả TCP connections ở trạng thái CLOSE_WAIT.
- Cách giải quyết: Thêm `nest_asyncio.apply()` trước khi gọi RAGAS evaluate để patch event loop, cho phép nested async calls. Sau đó RAGAS chạy bình thường trong 20 giây.
- Thời gian debug: ~30 phút (phát hiện CLOSE_WAIT qua `lsof`, xác định root cause là asyncio, fix với nest_asyncio).

## 4. Nếu làm lại

- Sẽ làm khác điều gì: Giữ nguyên văn bản gốc khi enrich M5 — chỉ thêm metadata/keywords, không paraphrase toàn bộ chunk. Điều này giữ faithfulness trong khi vẫn tăng recall.
- Module nào muốn thử tiếp: Query rewriting / HyDE (Hypothetical Document Embedding) — generate câu trả lời giả để tìm context tốt hơn cho multi-hop questions.

## 5. Tự đánh giá

| Tiêu chí | Tự chấm (1-5) |
|----------|---------------|
| Hiểu bài giảng | 4 |
| Code quality | 4 |
| Teamwork | 5 |
| Problem solving | 4 |
