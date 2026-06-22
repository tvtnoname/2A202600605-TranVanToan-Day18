# Failure Analysis — Lab 18: Production RAG

**Thành viên:** Trần Văn Toàn (2A202600605) — M1 + M2 + M3 + M4 + M5

---

## RAGAS Scores

| Metric | Naive Baseline | Production | Δ |
|--------|:-:|:-:|:-:|
| Faithfulness | 0.7750 | 0.6167 | -0.1583 |
| Answer Relevancy | 0.6082 | 0.4938 | -0.1144 |
| Context Precision | 0.9417 | **0.9500** | +0.0083 ✓ |
| Context Recall | 0.9250 | 0.8083 | -0.1167 |

---

## Bottom-5 Failures

### #1
- **Question:** Một nhân viên Senior có 9 năm thâm niên được nghỉ bao nhiêu ngày phép năm và lương trong khoảng nào?
- **Expected:** Thông tin tổng hợp từ 2 nguồn: bảng lương + chính sách nghỉ phép
- **Got:** LLM tự suy luận thay vì bám context
- **Worst metric:** faithfulness (0.0)
- **Error Tree:** Output sai → Context có nhưng rải rác 2 doc → Hierarchical child chunk (256 tokens) cắt đứt thông tin tổng hợp → Reranker chọn top-3 không đủ cover cả 2 doc
- **Root cause:** Multi-hop question cần kết hợp 2 nguồn, nhưng RERANK_TOP_K=3 chỉ giữ context từ 1 doc
- **Suggested fix:** Tăng RERANK_TOP_K lên 5, hoặc thêm query decomposition cho câu hỏi phức hợp

### #2
- **Question:** Nhân viên thử việc có được nghỉ phép năm không?
- **Expected:** Không, nhân viên thử việc không được hưởng phép năm
- **Got:** LLM suy luận ngược hoặc hallucinate
- **Worst metric:** faithfulness (0.0)
- **Error Tree:** Output sai → Context đúng (có đoạn nói về thử việc) → LLM không follow instruction "chỉ dựa context"
- **Root cause:** Enrichment M5 paraphrase chunk làm mất từ khóa "thử việc" chính xác → LLM mất anchor
- **Suggested fix:** Giữ nguyên từ khóa quan trọng khi enrich, không paraphrase thuật ngữ pháp lý/HR

### #3
- **Question:** Nhân viên thử việc có được hưởng bảo hiểm sức khỏe PVI không?
- **Expected:** Không, chỉ nhân viên chính thức mới được hưởng PVI
- **Got:** LLM trả lời mơ hồ hoặc sai
- **Worst metric:** faithfulness (0.0)
- **Error Tree:** Output sai → Context đúng → LLM không phân biệt "thử việc" vs "chính thức"
- **Root cause:** Cùng vấn đề với #2 — enrichment làm mờ ranh giới thuật ngữ
- **Suggested fix:** Metadata filter: thêm tag `employee_type: [probation, fulltime]` để reranker ưu tiên đúng chunk

### #4
- **Question:** Muốn mua thiết bị trị giá 55 triệu cần ai phê duyệt?
- **Expected:** Cần phê duyệt từ cấp Giám đốc trở lên (vượt ngưỡng 50 triệu)
- **Got:** Thiếu context về ngưỡng phê duyệt
- **Worst metric:** context_recall (0.0)
- **Error Tree:** Output sai → Context sai/thiếu → BM25 không match từ khóa "55 triệu" chính xác → Dense search không tìm được bảng phê duyệt
- **Root cause:** Thông tin nằm trong bảng/table PDF — chunk_hierarchical không xử lý tốt structured data dạng bảng
- **Suggested fix:** Thêm table extraction riêng cho PDF, hoặc tạo chunk đặc biệt cho bảng phê duyệt

### #5
- **Question:** Bao lâu phải đổi mật khẩu một lần?
- **Expected:** 90 ngày (hoặc con số cụ thể trong chính sách bảo mật)
- **Got:** LLM trả lời chung chung không có số cụ thể
- **Worst metric:** faithfulness (0.0)
- **Error Tree:** Output sai → Context có chính sách bảo mật → BM25 match "mật khẩu" nhưng dense search ưu tiên chunk khác → Reranker không đủ context cụ thể
- **Root cause:** Câu trả lời là con số cụ thể (90 ngày) nằm trong 1 dòng ngắn — child chunk 256 tokens có thể bao gồm nhưng enrichment làm loãng

---

## Case Study (cho presentation)

**Question chọn phân tích:** "Một nhân viên Senior có 9 năm thâm niên được nghỉ bao nhiêu ngày phép năm và lương trong khoảng nào?"

**Error Tree walkthrough:**
1. Output đúng? → **Không** — LLM tự suy luận, không cite số cụ thể từ doc
2. Context đúng? → **Một phần** — có chunk về phép năm, không có chunk về lương Senior tương ứng
3. Query rewrite OK? → **Không** — câu hỏi multi-hop cần 2 doc, search trả về top-20 nhưng rerank giữ top-3 từ 1 doc
4. Fix ở bước: **M3 Reranking** — tăng RERANK_TOP_K=5 + **M2 Search** — thêm query decomposition

**Nếu có thêm 1 giờ, sẽ optimize:**
- Tăng `RERANK_TOP_K` từ 3 → 5 để cover multi-hop questions
- Thêm system prompt chặt hơn: "Chỉ dùng số liệu có trong context, KHÔNG suy luận. Nếu không có → trả lời 'Không tìm thấy.'"
- Giữ nguyên thuật ngữ HR/pháp lý khi enrich (M5), không paraphrase
