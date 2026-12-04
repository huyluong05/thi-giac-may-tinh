export const conditions=[
  ['front','Mặt trước','Hướng camera vào mặt chính.'],
  ['back','Mặt sau','Chụp mặt đối diện mặt chính.'],
  ['left','Bên trái','Di chuyển sang bên trái tài sản.'],
  ['right','Bên phải','Di chuyển sang bên phải tài sản.'],
  ['oblique_left','Góc nghiêng trái','Chụp xiên để thấy hai mặt.'],
  ['oblique_right','Góc nghiêng phải','Chụp xiên từ phía còn lại.'],
  ['top','Nhìn từ trên','Chụp từ trên xuống khi an toàn.'],
  ['near','Khoảng cách gần','Tiến gần nhưng giữ đủ phần cần ghi nhận.'],
  ['far','Khoảng cách xa','Lùi xa để tài sản xuất hiện nhỏ hơn.'],
  ['normal_light','Ánh sáng thường','Giữ ánh sáng đều và hình ảnh rõ.'],
  ['low_light','Ánh sáng yếu','Giữ tài sản vẫn nhìn thấy và có thể gán nhãn.'],
  ['backlit','Ngược sáng','Đặt nguồn sáng ở phía sau tài sản.'],
  ['partially_occluded','Che khuất một phần','Giữ phần còn thấy đủ để xác định đối tượng.'],
  ['complex_background','Nền phức tạp','Giữ các vật thể và chi tiết xung quanh trong khung hình.']
];
export const purposeLabels={train:'Huấn luyện',val:'Validation thực tế độc lập',holdout:'Final holdout được bảo vệ'};
export const conditionLabel=Object.fromEntries(conditions.map(([key,name])=>[key,name]));
export const collectionActions={insufficient_ground_truth:'Cần ground truth để xác định nguyên nhân',
  collect_independent_assets:'Thu tài sản hoặc địa điểm độc lập',collect_confusable_pairs:'Chụp rõ đặc điểm phân biệt giữa hai lớp',
  collect_small_objects:'Thu vật thể nhỏ hoặc ở xa',collect_occluded_objects:'Thu vật thể bị che một phần, thấy rõ vùng gán nhãn',
  collect_hard_negatives:'Thu thêm ảnh nền dễ nhầm và duyệt đầy đủ'};
export const reasonLabel={
  manual:'Chụp thủ công',priority:'Mẫu ưu tiên',periodic:'Lấy mẫu định kỳ',same_sha256:'Trùng SHA-256',
  perceptual_match:'Ảnh gần trùng',resolution_below_minimum:'Ảnh dưới kích thước tối thiểu',
  severe_blur:'Ảnh quá mờ',too_dark:'Ảnh quá tối',below_priority_threshold:'Dưới ngưỡng ưu tiên',
  invalid_image:'Không giải mã được frame',image_too_large:'Frame vượt giới hạn pixel',
  unsupported_image:'Định dạng ảnh không phù hợp',
  low_confidence:'Tin cậy thấp',small_object:'Vật thể nhỏ',new_confirmed_condition:'Điều kiện mới đã xác nhận',
  image_novelty:'Khác biệt với mẫu trong phiên',weak_class:'Lớp có AP50 thấp trên báo cáo',
  low_camera_coverage:'Lớp ít mẫu camera',user_missed:'Người dùng ghi nhận bỏ sót',user_wrong_class:'Người dùng ghi nhận nhầm lớp',
  user_background:'Người dùng đánh dấu ảnh nền',confirmed_occlusion:'Che khuất đã xác nhận',
  soft_focus:'Mờ nhẹ',low_light:'Thiếu sáng',overexposed:'Sáng mạnh'
};
export const reviewLabel={pending_review:'Chờ xem',needs_detailed_review:'Chờ duyệt chi tiết',rejected:'Đã từ chối'};
export const sessionLabel={active:'Đang mở',paused:'Tạm dừng',ended:'Đã kết thúc'};
export const outcomeLabel={saved:'Đã lưu',exact_duplicate:'Trùng hoàn toàn',near_duplicate:'Gần trùng',
  quality_rejected:'Loại do chất lượng',low_priority:'Bỏ qua do điểm ưu tiên'};

export function videoOffset(ms){
  const seconds=Math.floor(ms/1000);
  return [Math.floor(seconds/3600),Math.floor(seconds/60)%60,seconds%60].map(value=>String(value).padStart(2,'0')).join(':')+
    '.'+String(ms%1000).padStart(3,'0');
}
