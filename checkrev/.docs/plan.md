Được. Tôi khuyên không đặt bài toán chính là “tự động vẽ event timeline”, mà tinh chỉnh thành:
> **Phát hiện và giải thích sự chuyển đổi của các claim theo thời gian trong tài liệu có nhiều phiên bản, phân biệt cập nhật sự kiện với sửa sai, mâu thuẫn và nhiễu biên tập; đầu ra là timeline có dẫn chứng.**
Tên đề tài tiếng Anh có thể là:
Revision-Aware Temporal Claim Change and Conflict Detection in Evolving Documents
Vì sao cách này hợp ICDAR hơn?
CFP ICDAR 2027 có các chủ đề như extracting document semantics, document representation modeling, document forensics and provenance, và gold-standard benchmarks and datasets. Vì vậy, hãy xem mỗi Wikipedia page là một tài liệu có cấu trúc và lịch sử phiên bản: nội dung, section, bảng, trích dẫn, revision ID và timestamp. Đóng góp của bạn sẽ là phân tích ý nghĩa của thay đổi trong tài liệu và truy nguyên nó về bằng chứng, thay vì chỉ dựng temporal KG. Tuy nhiên, Wikipedia là văn bản số chứ không phải ảnh tài liệu, nên bài vẫn cần nhấn mạnh góc nhìn document analysis rõ ràng. (icdar2027.org)
Định nghĩa bài toán thật rõ
Một chỗ dễ gây nhầm là từ “conflict”. Tôi đề nghị phân biệt:
Cập nhật theo thời gian: Hai claim khác nhau nhưng hợp lệ ở những khoảng thời gian khác nhau.
Sửa sai hoặc rút lại: Revision mới sửa hoặc loại bỏ claim cũ.
Mâu thuẫn chưa được giải quyết: Hai claim không tương thích, cùng nói về một đối tượng/quan hệ và có khoảng thời gian hiệu lực chồng lấn.
Tranh chấp biên tập: Nội dung bị thêm rồi revert; đây là dấu hiệu về hoạt động biên tập, chưa đủ để kết luận claim ngoài đời là sai.
Với mỗi claim, lưu hai mốc thời gian riêng:
Event/valid time: Sự kiện hoặc trạng thái được nói đến xảy ra khi nào?
Revision time: Claim được thêm, sửa hoặc xóa khỏi page lúc nào?
Như vậy, timeline của bạn biểu diễn được cả diễn biến được mô tả và lịch sử tài liệu.
Benchmark gần nhất và cách dùng
Benchmark	Dùng được vào đâu?	Không nên xem là gì?
TACTICAL (2026)	Benchmark gần nhất. Tạo các cặp revision Wikipedia theo năm, gán nhãn no change / atomic change / multiple changes. Dùng làm baseline cho nhận diện thay đổi có ý nghĩa và mức độ nguyên tử. (journals.sagepub.com)	Không nên coi bài toán của bạn đã mới chỉ vì cũng dựng timeline từ revision.
WikiSTAR-Bench (2026)	1.387 cặp section revision được người gán nhãn; có các loại như thông tin mới, thông tin bị xóa, làm rõ, thay đổi cách diễn giải và sửa đổi phi khoa học. Có thể tham khảo taxonomy và thiết kế annotation. (arxiv.org)	Dữ liệu tập trung vào bài khoa học Wikipedia, với 29 bài; không đại diện đầy đủ cho lịch sử, chính trị, tiểu sử hay các loại sự kiện khác.
TokTrack	Hữu ích cho việc xác định token/nội dung đến từ revision nào; có thể hỗ trợ phần provenance. (cdn.aaai.org)	Provenance ở mức token không thay thế nhãn ngữ nghĩa như “sửa sai” hay “mâu thuẫn”.
NewsEdits	Tập lớn về lịch sử revision bài báo và các thao tác thêm, xóa, sửa, di chuyển câu; có thể tham khảo cách căn chỉnh nội dung giữa phiên bản hoặc thử chuyển miền. (aclanthology.org)	Không phải benchmark chuyên cho lịch sử Wikipedia hay mâu thuẫn claim.
FRESCO / TRACE (2026)	FRESCO kiểm tra chọn bằng chứng mới/cũ trong bối cảnh thông tin thay đổi; TRACE kiểm tra suy luận thời gian và chỉnh sửa kiến thức. Có thể dùng làm benchmark phụ cho truy xuất hoặc suy luận downstream. (arxiv.org)	Không thay thế benchmark ở cấp claim–revision–provenance mà bài của bạn cần.
Nhận định: Trong các benchmark trên, tôi chưa thấy benchmark nào đồng thời gán nhãn ở cấp claim rằng thay đổi là cập nhật theo thời gian, sửa sai, mâu thuẫn chưa giải quyết hay revert biên tập, đồng thời lưu cả thời điểm sự kiện và bằng chứng trong revision. Đây có thể là khoảng trống benchmark cho đề tài của bạn—nhưng nên xác nhận thêm bằng systematic literature review trước khi tuyên bố novelty.
Đề xuất bài toán và benchmark tối thiểu
Input: Một chuỗi revision của page, gồm nội dung, section, timestamp và citation/reference.
Output: Với mỗi claim cũ–mới đã được căn chỉnh:
loại quan hệ giữa claim cũ và mới;
event time và revision time;
đoạn văn làm bằng chứng;
citation/reference liên quan;
trạng thái trên timeline: còn hiệu lực, được cập nhật, bị rút lại, mâu thuẫn hoặc chưa xác định.
Tách nhãn thành hai trục sẽ giúp annotation ít nhập nhằng hơn:
Thay đổi ngữ nghĩa: giữ nguyên/diễn đạt lại, thêm, xóa, cập nhật trạng thái, sửa/rút lại, mâu thuẫn, chưa rõ.
Thao tác biên tập: thêm, sửa, xóa, revert, định dạng hoặc nhiễu.
Với bản thử nghiệm, bắt đầu bằng một nhóm page được chọn có chủ đích, rồi lấy các cặp revision chứa thay đổi có ý nghĩa. Cần có người gán nhãn và adjudication, vì timestamp của revision tự nó không chứng minh claim mới là đúng; nếu muốn đánh giá đúng/sai sự kiện, phải kiểm tra thêm nguồn được trích dẫn hoặc nguồn ngoài. Khi chia dữ liệu, dùng article-disjoint split và time-based split, không chia ngẫu nhiên các revision của cùng một page sang cả train lẫn test. TACTICAL cũng dùng split theo entity và theo thời gian để kiểm tra khả năng tổng quát hóa. (journals.sagepub.com)
Câu hỏi nghiên cứu có thể đưa vào proposal
> **Việc sử dụng cấu trúc tài liệu—section, bảng, citation và lịch sử revision—có giúp phân biệt cập nhật sự kiện với sửa sai, mâu thuẫn và nhiễu biên tập tốt hơn so với chỉ dùng text diff hay không?**
Đây là điểm làm bài có dáng dấp ICDAR hơn: bạn nghiên cứu cách tài liệu được cấu trúc, thay đổi và lưu bằng chứng, còn temporal KG/timeline là đầu ra hoặc ứng dụng.
Kết luận trước
Có benchmark dùng lại được, nhưng chưa có benchmark nào trong số tôi kiểm tra đánh giá đúng bài toán “phát hiện mâu thuẫn giữa các claim qua revision và xác định mâu thuẫn đó đã được sửa hay chưa”.
Vì vậy, tôi đề xuất phương án tận dụng benchmark có sẵn cho các bài toán con, rồi tạo một phần mở rộng nhỏ chỉ cho nhãn conflict/resolution:
WikiSTAR-Bench làm benchmark chính cho phân loại thay đổi ngữ nghĩa giữa hai phiên bản một section.
TACTICAL làm benchmark phụ cho phát hiện có thay đổi đáng kể hay không và thay đổi đơn hay nhiều.
Nếu muốn tuyên bố có đóng góp về conflict detection, cần tự gán nhãn thêm một tập nhỏ có schema rõ ràng. Không nên lấy nhãn “atomic change” của TACTICAL làm nhãn “conflict”.
1. Có thể tái sử dụng gì?
WikiSTAR-Bench — lựa chọn tốt nhất để tái sử dụng
WikiSTAR-Bench có 1.387 ví dụ ở mức section revision, thuộc 29 bài Wikipedia trong ba lĩnh vực: Biology, Computer Science và Neuroscience. Mỗi ví dụ có văn bản section trước/sau, revision ID, thời gian, tác giả và nhãn do người gán; một ví dụ có thể mang nhiều nhãn. Taxonomy bao gồm thêm/bớt thông tin khoa học, làm rõ, thay đổi cách diễn giải, thêm/bớt tài liệu tham khảo và sửa đổi không mang nội dung khoa học.  (huggingface.co)
Dùng được cho: phát hiện thay đổi có ý nghĩa so với chỉnh sửa hình thức; phân loại loại thay đổi; kiểm tra mô hình có hiểu nội dung section thay đổi không.
Không dùng trực tiếp để kết luận: hai claim có mâu thuẫn về cùng một sự kiện hay một claim đã được xác minh là sai. Các nhãn của benchmark không biểu diễn trực tiếp quan hệ “cập nhật theo thời gian / sửa sai / mâu thuẫn chưa giải quyết”.  (huggingface.co)
TACTICAL — benchmark phụ cho thay đổi theo thời gian
TACTICAL có 10.605 cặp revision: 2.327 cặp được gán là có thay đổi và 8.278 là không thay đổi; trong nhóm có thay đổi, 773 là atomic và 1.554 là multiple. Dữ liệu có tên bài, timestamp và nội dung hai revision.  (journals.sagepub.com)
Tuy nhiên, nhãn TACTICAL được tạo bằng heuristic và được kiểm tra trên các mẫu ngẫu nhiên, chứ không phải toàn bộ tập là gold labels do người gán nhãn. Do đó, nên dùng nó làm benchmark phụ hoặc weak supervision, không dùng như bộ kiểm tra vàng duy nhất cho conflict detection.  (journals.sagepub.com)
Tóm lại:
Câu hỏi muốn đánh giá	Benchmark phù hợp
Có thay đổi đáng kể giữa hai revision không?	TACTICAL
Thay đổi thuộc loại nào, có ý nghĩa hay chỉ là chỉnh sửa thường?	WikiSTAR-Bench
Hai claim mâu thuẫn về cùng sự kiện/thời gian không?	Cần nhãn bổ sung
Mâu thuẫn đã được sửa, bị revert hay còn chưa giải quyết?	Cần nhãn bổ sung
2. Bài toán nên chốt thế nào?
Tôi đề xuất định nghĩa bài toán chính là:
> **Revision-level temporal claim transition analysis:** từ hai revision liên tiếp của một section, nhận diện claim nào thay đổi, xác định quan hệ giữa claim cũ và mới, rồi gắn bằng chứng và thời điểm.
Điểm mấu chốt là tách ba việc thường bị gộp thành “conflict”:
Semantic transition: claim được thêm, xóa, cập nhật hay giữ nguyên?
Conflict status: hai claim có thực sự không tương thích về cùng sự kiện và khoảng thời gian không?
Resolution status: claim cũ có được sửa với bằng chứng, bị revert, hay vẫn chưa rõ?
Cách này cũng làm đề tài document-centric hơn: mô hình phải xử lý section, văn bản hai phiên bản, citation và metadata revision — không chỉ tạo triplet rồi xếp theo ngày.
3. Nếu cần dataset mới: tạo phần mở rộng nhỏ như thế nào?
Không cần xây lại toàn bộ dataset từ đầu. Có thể lấy các ví dụ có thay đổi từ TACTICAL và WikiSTAR, sau đó gán nhãn thêm một Conflict/Resolution Extension. Tập mới chỉ cần bao phủ các trường hợp mà benchmark hiện tại chưa phân biệt.
Schema đề xuất
Trường	Ý nghĩa
`page_id`, `section`	Bài và section chứa thay đổi
`rev_old_id`, `rev_old_time`	ID và thời điểm revision trước
`rev_new_id`, `rev_new_time`	ID và thời điểm revision sau
`text_old`, `text_new`	Nội dung section trước/sau
`claim_old`, `claim_new`	Claim đã căn chỉnh giữa hai revision
`event_time_old`, `event_time_new`	Thời điểm sự kiện mà claim nói tới; cho phép `unknown`
`semantic_transition`	`NO_CHANGE`, `ADD`, `DELETE`, `STATE_UPDATE`, `CONTRADICTION`, `UNCERTAIN`
`resolution_status`	`NOT_APPLICABLE`, `SOURCE_BACKED_CORRECTION`, `REVERTED`, `UNRESOLVED`, `UNKNOWN`
`evidence_span_old/new`	Đoạn văn làm căn cứ cho từng claim
`citation_ids_old/new`	Reference ID liên quan trong Wikipedia
Nên giữ riêng `revision_time` và `event_time`. Revision date cho biết khi nào nội dung trang được sửa, không tự động cho biết sự kiện xảy ra vào ngày đó.
Ví dụ minh họa
Giả sử hai revision của section kết quả bầu cử là:
Revision	Claim	Citation
2020-03-10	“Ứng viên A thắng cuộc bầu cử năm 2018.”	`ref_7`
2021-06-02	“Ứng viên B thắng cuộc bầu cử năm 2018.”	`ref_12`
Nhãn có thể là:
```json
{
  "semantic_transition": "CONTRADICTION",
  "event_time_old": "2018",
  "event_time_new": "2018",
  "resolution_status": "UNRESOLVED",
  "evidence_span_old": "Ứng viên A thắng cuộc bầu cử năm 2018.",
  "evidence_span_new": "Ứng viên B thắng cuộc bầu cử năm 2018.",
  "citation_ids_old": ["ref_7"],
  "citation_ids_new": ["ref_12"]
}
```
Nếu kiểm tra `ref_7` và `ref_12` cho thấy nội dung mới dựa trên nguồn đáng tin cậy sửa lại claim cũ, nhãn có thể là `SOURCE_BACKED_CORRECTION`. Nếu chưa kiểm tra được nguồn, không nên tự kết luận claim nào đúng: chỉ đánh dấu mâu thuẫn chưa giải quyết.
Ngược lại, nếu revision đầu nói “A hiện là huấn luyện viên”, còn revision sau nói “A đã rời vị trí năm 2022 và B kế nhiệm”, đó có thể là `STATE_UPDATE`, không phải conflict — vì hai trạng thái thuộc các khoảng thời gian khác nhau.
4. Một thiết kế thực tế cho bài ICDAR
Dùng WikiSTAR-Bench để đánh giá phân loại thay đổi ở mức section.
Dùng TACTICAL để so sánh phát hiện change/no-change và atomic/multiple change.
Tạo một tập mở rộng conflict/resolution nhỏ, tập trung vào các cặp revision có claim về cùng entity–relation–event.
Chia train/test theo bài Wikipedia, không chia ngẫu nhiên revision của cùng bài vào hai phía; nếu không, mô hình có thể thấy nội dung của cùng bài trong cả train và test.
Đánh giá bằng macro-F1 cho nhãn thay đổi/mâu thuẫn, F1 cho căn chỉnh claim và đoạn bằng chứng, cùng độ chính xác của event-time khi thời gian được nêu rõ.
Khuyến nghị cuối: nếu mục tiêu là nộp ICDAR, hãy dùng tên bài toán kiểu “revision-aware document semantic change and evidence-based conflict analysis”. Tái sử dụng WikiSTAR và TACTICAL cho các benchmark con; chỉ tạo dataset mới cho phần mâu thuẫn và cách mâu thuẫn được xử lý.
Đây là cách vừa tận dụng dữ liệu sẵn có, vừa không tuyên bố benchmark hiện tại đo được thứ mà nó thực ra chưa gán nhãn.