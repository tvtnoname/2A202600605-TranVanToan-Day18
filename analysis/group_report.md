# Group Report — Lab 18: Production RAG

**Thành viên:** Trần Văn Toàn (2A202600605)  
**Ngày:** 2026-06-22

## Thành viên & Phân công

| Tên | Module | Hoàn thành | Tests pass |
|-----|--------|-----------|-----------|
| Trần Văn Toàn | M1: Chunking | ✓ | 8/8 |
| Trần Văn Toàn | M2: Hybrid Search | ✓ | 5/5 |
| Trần Văn Toàn | M3: Reranking | ✓ | 5/5 |
| Trần Văn Toàn | M4: Evaluation | ✓ | 4/4 |

## Kết quả RAGAS

| Metric | Naive Baseline | Production | Δ |
|--------|:-:|:-:|:-:|
| Faithfulness | 0.7750 | 0.6167 | -0.1583 |
| Answer Relevancy | 0.6082 | 0.4938 | -0.1144 |
| Context Precision | 0.9417 | **0.9500** | +0.0083 ✓ |
| Context Recall | 0.9250 | 0.8083 | -0.1167 |

## Key Findings

1. **Biggest improvement:** Context Precision tăng lên 0.95 nhờ CrossEncoder Reranker (M3) lọc chính xác hơn — reranking loại bỏ được các chunk không liên quan mà hybrid search trả về.

2. **Biggest challenge:** M5 Enrichment (LLM paraphrase từng chunk qua OpenAI) làm giảm faithfulness — khi enrich, các thuật ngữ cụ thể như "thử việc", "90 ngày", "Giám đốc" bị paraphrase thành dạng chung chung khiến LLM không có anchor rõ ràng để cite.

3. **Surprise finding:** Basic Baseline lại có faithfulness (0.775) cao hơn Production (0.617). Nguyên nhân: paragraph chunking đơn giản giữ nguyên văn bản gốc, LLM dễ cite hơn. Production pipeline enrich + hierarchical chunk vô tình "làm loãng" thông tin cụ thể.

## Presentation Notes (5 phút)

1. **RAGAS scores:** Baseline vs Production — context_precision là metric duy nhất cải thiện (+0.008), các metric khác giảm do M5 enrichment side effect

2. **Biggest win — M3 Reranking:** CrossEncoder reranker giúp precision đạt 0.95, filter được noise từ BM25+Dense top-20 xuống còn top-3 chất lượng cao

3. **Case study — failure #1:** Câu hỏi multi-hop "Senior 9 năm thâm niên — phép + lương?" cần 2 doc khác nhau, nhưng RERANK_TOP_K=3 chỉ giữ context từ 1 doc → LLM hallucinate phần còn lại. Error Tree: Output sai → Context thiếu → Reranker top-k quá thấp

4. **Next optimization nếu có thêm 1 giờ:** Tăng RERANK_TOP_K=5, thêm system prompt chặt "không suy luận ngoài context", và giữ nguyên thuật ngữ khi enrich M5
