
"""
Rice Leaf Disease Classification
Run: streamlit run app.py
"""

import importlib
import json
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, ImageOps
from tensorflow import keras


def render_html(content, unsafe_allow_html=True):
    """
    Hiển thị HTML/CSS qua st.markdown.
    Markdown coi dòng thụt từ 4 dấu cách là khối code và coi dòng trống
    là điểm kết thúc khối HTML, nên phải bỏ thụt đầu dòng và dòng trống
    trước khi đưa vào, nếu không HTML sẽ hiện ra dạng chữ <div ...>.
    """
    lines = [line.strip() for line in str(content).splitlines()]
    clean = "\n".join(line for line in lines if line)
    st.markdown(clean, unsafe_allow_html=True)


# =========================================================
# 1. CẤU HÌNH VÀ TÊN LỚP
# =========================================================

MODEL_LABELS = {
    "mobilenetv2": "MobileNetV2",
    "densenet121": "DenseNet121",
}

VIETNAMESE_NAMES = {
    "bacterialleafblight": "Bạc lá (Bacterial Leaf Blight)",
    "brownspot": "Đốm nâu (Brown Spot)",
    "healthyriceleaf": "Lá khỏe mạnh (Healthy)",
    "leafblast": "Đạo ôn lá (Leaf Blast)",
    "leafscald": "Cháy bìa lá (Leaf Scald)",
    "sheathblight": "Khô vằn (Sheath Blight)",
}

DISEASE_INFO = {
    "bacterialleafblight": {
        "name": "Bệnh bạc lá",
        "cause": "Vi khuẩn Xanthomonas oryzae pv. oryzae.",
        "symptoms": [
            "Vết bệnh thường xuất hiện từ chóp lá hoặc mép lá.",
            "Vết bệnh ban đầu có dạng úng nước, sau chuyển vàng và trắng đục.",
            "Vết bệnh lan dọc theo chiều dài phiến lá, mép vết bệnh thường gợn sóng.",
            "Khi bệnh nặng, lá khô cháy và có thể chết toàn bộ.",
        ],
    },

    "brownspot": {
        "name": "Bệnh đốm nâu",
        "cause": "Nấm Bipolaris oryzae.",
        "symptoms": [
            "Xuất hiện các đốm nhỏ hình tròn hoặc hình bầu dục trên lá.",
            "Vết bệnh có màu nâu, thường có vùng vàng xung quanh.",
            "Các đốm bệnh có thể liên kết thành vùng tổn thương lớn.",
            "Bệnh nặng làm giảm diện tích lá xanh và khả năng quang hợp.",
        ],
    },

    "healthyriceleaf": {
        "name": "Lá lúa khỏe mạnh",
        "cause": "Không ghi nhận triệu chứng điển hình của các bệnh thuộc bộ dữ liệu.",
        "symptoms": [
            "Phiến lá có màu xanh tương đối đồng đều.",
            "Không xuất hiện các vết bệnh đặc trưng như đốm nâu hoặc vết cháy.",
            "Lá không có biểu hiện khô cháy hoặc hoại tử lan rộng.",
            "Hình thái lá nhìn chung bình thường.",
        ],
    },

    "leafblast": {
        "name": "Bệnh đạo ôn lá",
        "cause": "Nấm Pyricularia oryzae (Magnaporthe oryzae).",
        "symptoms": [
            "Vết bệnh thường có hình thoi hoặc hình mắt én.",
            "Phần giữa vết bệnh có màu xám trắng.",
            "Viền vết bệnh thường có màu nâu.",
            "Nhiều vết bệnh có thể liên kết làm lá khô và chết.",
        ],
    },

    "leafscald": {
        "name": "Bệnh cháy bìa lá",
        "cause": "Nấm Microdochium oryzae (tên đồng nghĩa: Monographella albescens).",
        "symptoms": [
            "Vết bệnh thường bắt đầu từ chóp lá hoặc mép lá.",
            "Vết bệnh lan dọc theo phiến lá, tạo các dải màu vàng nâu hoặc nâu.",
            "Vùng bệnh có thể xuất hiện các dải màu sáng và tối xen kẽ.",
            "Khi bệnh nặng, phần lá bị bệnh khô và cháy.",
        ],
    },

    "sheathblight": {
        "name": "Bệnh khô vằn",
        "cause": "Nấm Rhizoctonia solani.",
        "symptoms": [
            "Vết bệnh thường xuất hiện trên bẹ lá gần mặt nước.",
            "Vết bệnh có dạng bầu dục hoặc hình elip.",
            "Vùng bệnh thường có màu xám xanh ở giữa và viền nâu.",
            "Bệnh có thể lan từ bẹ lá lên phiến lá, tạo các mảng cháy loang lổ.",
        ],
    },
}


def class_key(class_name):
    return "".join(
        ch for ch in str(class_name).lower()
        if ch.isalnum()
    )


def display_name(class_name):
    key = class_key(class_name)
    return VIETNAMESE_NAMES.get(key, str(class_name))


# =========================================================
# 2. CẤU HÌNH STREAMLIT
# =========================================================

st.set_page_config(
    page_title="Dự đoán bệnh trên lá lúa",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =========================================================
# 3. CSS - GIAO DIỆN XANH LÁ NHẠT, CHỮ ĐEN
# =========================================================

render_html(
    """
    <style>

    /* Tăng kích thước chữ cơ sở */
    html {
        font-size: 112%;
    }

    .stApp {
        background: #FFFFFF;
        color: #000000;
    }

    [data-testid="stHeader"] {
        background: #FFFFFF;
    }

    [data-testid="stSidebar"] {
        background: #E8F3EA;
        border-right: 1px solid #D0E2D4;
    }

    [data-testid="stSidebar"] * {
        color: #17251B !important;
    }

    .block-container {
        padding-top: 1.3rem;
        padding-bottom: 2.5rem;
        max-width: 1500px;
    }

    /* Tiêu đề chính */

    .hero {
        text-align: center;
        padding: 1.3rem 1rem 1.5rem;
        background: #FFFFFF;
        border: 1px solid #D0E5D5;
        border-radius: 18px;
        margin-bottom: 1.5rem;
    }

    .hero-title {
        color: #1B8A3A !important;
        font-size: 2.1rem;
        font-weight: 850;
        margin: 0;
        line-height: 1.3;
    }

    .hero-subtitle {
        color: #000000 !important;
        font-size: 1.15rem;
        margin-top: .5rem;
    }

    /* Tiêu đề các khu vực */

    .section-label {
        color: #263A2C;
        font-size: 1.05rem;
        font-weight: 800;
        letter-spacing: .04em;
        margin: .3rem 0 .9rem;
    }

    /* Khung nội dung */

    .panel {
        background: #FFFFFF;
        border: 1px solid #D3E4D7;
        border-radius: 17px;
        padding: 1.2rem;
        min-height: 100%;
        box-shadow: 0 3px 12px rgba(30, 80, 45, .05);
    }

    .panel-title {
        color: #17251B;
        font-size: 1.35rem;
        font-weight: 800;
        margin-bottom: .9rem;
    }

    /* Thẻ kết quả mô hình */

    .model-card {
        min-height: 13rem;
        background: #FFFFFF;
        border: 1px solid #D3E4D7;
        border-radius: 17px;
        padding: 1.2rem;
        margin-bottom: .9rem;
        box-shadow: 0 3px 12px rgba(30, 80, 45, .05);
    }

    .model-name {
        white-space: nowrap;
        color: #17251B;
        font-size: 1.35rem;
        font-weight: 800;
    }

    .prediction-name {
        color: #17251B;
        font-size: 1.55rem;
        font-weight: 850;
        margin: .7rem 0 .35rem;
    }

    .muted {
        color: #34483A;
        font-size: 1rem;
    }

    .confidence-row {
        display: flex;
        justify-content: space-between;
        color: #17251B;
        font-size: 1.1rem;
        margin-top: .9rem;
    }

    /* Thanh độ tin cậy */

    .meter {
        height: 13px;
        background: #E1EAE3;
        border-radius: 20px;
        overflow: hidden;
        margin: .45rem 0 .8rem;
    }

    .meter-fill {
        height: 100%;
        background: #20A568;
        border-radius: 20px;
    }

    /* Nhãn mức độ tin cậy */

    .pill {
        display: inline-block;
        padding: .35rem .8rem;
        border-radius: 30px;
        background: #E6F3E9;
        color: #17251B;
        font-size: .95rem;
        font-weight: 750;
    }

    /* Khung thông tin bệnh */

    .info-box {
        background: #F0F8F1;
        border: 1px solid #D3E5D7;
        padding: 1rem;
        border-radius: 12px;
        color: #17251B;
        margin: .8rem 0;
    }

    /* Khu vực tải ảnh */

    div[data-testid="stFileUploader"] {
        background: #FFFFFF;
        padding: .9rem;
        border: 1px dashed #63A77A;
        border-radius: 14px;
    }

    div[data-testid="stFileUploader"] * {
        color: #17251B !important;
    }

    /* Khung mở rộng */

    [data-testid="stExpander"] {
        background: #FFFFFF;
        border: 1px solid #D3E4D7;
        border-radius: 12px;
        color: #17251B;
    }

    /* Thống kê */

    [data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1px solid #D3E4D7;
        padding: .9rem;
        border-radius: 12px;
    }

    [data-testid="stMetricLabel"],
    [data-testid="stMetricValue"] {
        color: #17251B !important;
    }

    /* Nút bấm */

    .stButton button {
        background: #DCEFE1;
        color: #17251B !important;
        border: 1px solid #B9D7C1;
        border-radius: 10px;
        font-weight: 750;
    }

    [data-testid="stAlert"] {
        border-radius: 12px;
    }

    /* Thanh xác suất Top 3 */

    .probability-row {
        margin: 1rem 0;
    }

    .probability-label {
        display: flex;
        justify-content: space-between;
        align-items: center;
        color: #17251B;
        font-size: 1.05rem;
        margin-bottom: .4rem;
        gap: 1rem;
    }

    .probability-track {
        height: 13px;
        width: 100%;
        background: #E1EAE3;
        border-radius: 20px;
        overflow: hidden;
    }

    .probability-fill {
        height: 100%;
        background: #20A568;
        border-radius: 20px;
    }

    /* Nội dung chữ chung */

    .stMarkdown,
    .stMarkdown p,
    .stMarkdown li,
    .stText,
    label {
        color: #17251B;
    }

    input,
    textarea {
        color: #17251B !important;
        background: #FFFFFF !important;
    }

    [data-testid="stImage"] {
        display: flex;
        justify-content: center;
    }

    [data-testid="stImage"] img {
        border-radius: 12px;
    }

    .probability-label,
    .probability-label * {
        background: transparent !important;
    }

    /* Khung đối chiếu khi chưa có ảnh */

    .compare-box {
        background: #F0F8F1;
        border: 1px solid #D3E5D7;
        padding: 1rem;
        border-radius: 12px;
        color: #17251B;
    }

    /* Giữ giao diện sáng kể cả khi Streamlit đang ở chế độ tối */

    header[data-testid="stHeader"],
    [data-testid="stToolbar"],
    [data-testid="stToolbar"] * {
        background: #FFFFFF !important;
        color: #000000 !important;
    }

    section[data-testid="stSidebar"],
    section[data-testid="stSidebar"] > div {
        background: #E8F3EA !important;
    }

    [data-testid="stVerticalBlockBorderWrapper"] {
        background: #FFFFFF;
        border-color: #D3E4D7 !important;
        border-radius: 17px !important;
    }

    [data-testid="stExpander"] details,
    [data-testid="stExpander"] summary {
        background: #FFFFFF !important;
    }

    [data-testid="stExpander"] *,
    [data-testid="stCaptionContainer"],
    [data-testid="stCaptionContainer"] *,
    .stApp h1, .stApp h2, .stApp h3 {
        color: #17251B !important;
    }

    [data-testid="stFileUploaderDropzone"],
    [data-testid="stFileUploaderFile"] {
        background: #F4FAF5 !important;
    }

    [data-testid="stFileUploaderDropzone"] button {
        background: #FFFFFF !important;
        border: 1px solid #B9D7C1 !important;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# 4. THANH ĐIỀU HƯỚNG BÊN TRÁI
# =========================================================

with st.sidebar:

    st.markdown("## 🌱 Rice Leaf AI")

    st.caption(
        "Hệ thống hỗ trợ nhận diện bệnh trên lá lúa"
    )

    st.markdown("---")

    st.markdown("**Điều hướng**")

    st.markdown("🏠  Trang dự đoán")
    st.markdown("📊  So sánh mô hình")
    st.markdown("🌿  Thông tin bệnh")

    st.markdown("---")

    st.markdown("**Mô hình sử dụng**")

    st.markdown("- MobileNetV2")
    st.markdown("- DenseNet121")

    st.markdown("---")

    st.info(
        "Kết quả từ AI chỉ mang tính tham khảo. "
        "Cần đối chiếu với triệu chứng thực tế trên đồng ruộng."
    )


# =========================================================
# 5. TIÊU ĐỀ TRANG
# =========================================================

render_html(
    """
    <div class="hero">

        <div class="hero-title">
            🌾 HỆ THỐNG DỰ ĐOÁN BỆNH TRÊN LÁ LÚA
        </div>

        <div class="hero-subtitle">
            Tải ảnh lá lúa để phân tích đồng thời
            bằng MobileNetV2 và DenseNet121
        </div>

    </div>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# 6. KIỂM TRA MÔ HÌNH
# =========================================================

AVAILABLE_MODELS = {}
MODEL_ERRORS = {}

for model_name in MODEL_LABELS:

    try:

        config = importlib.import_module(
            f"src.{model_name}.config"
        )

        if config.FINAL_MODEL_PATH.exists():

            AVAILABLE_MODELS[model_name] = config

        else:

            MODEL_ERRORS[model_name] = (
                f"Không tìm thấy mô hình: "
                f"{config.FINAL_MODEL_PATH}"
            )

    except Exception as error:

        MODEL_ERRORS[model_name] = str(error)


# =========================================================
# 7. TẢI MÔ HÌNH VÀ DANH SÁCH LỚP
# =========================================================

@st.cache_resource
def load_model(model_path):

    return keras.models.load_model(model_path)


@st.cache_data
def load_class_names(class_names_path):

    path = Path(class_names_path)

    if not path.exists():

        raise FileNotFoundError(
            f"Không tìm thấy danh sách lớp: {path}"
        )

    with open(
        path,
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


# =========================================================
# 8. HÀM DỰ ĐOÁN
# =========================================================

def predict_for_model(model_name, config, image):

    image_utils = importlib.import_module(
        f"src.{model_name}.image_utils"
    )

    model = load_model(
        str(config.FINAL_MODEL_PATH)
    )

    class_names = load_class_names(
        str(config.CLASS_NAMES_PATH)
    )

    if model.output_shape[-1] != len(class_names):

        raise ValueError(
            f"Mô hình có {model.output_shape[-1]} lớp "
            f"nhưng class_names.json có {len(class_names)} lớp."
        )

    # Tiền xử lý ảnh theo từng mô hình

    prepared = image_utils.prepare_pil_image(image)

    model_input = image_utils.to_model_input(
        prepared
    )

    # Dự đoán xác suất

    probabilities = model.predict(
        model_input,
        verbose=0
    )[0]

    if len(probabilities) != len(class_names):

        raise ValueError(
            "Số xác suất dự đoán không khớp số lớp."
        )

    # Sắp xếp xác suất giảm dần

    order = np.argsort(probabilities)[::-1]

    best = int(order[0])

    return {
        "class_names": class_names,
        "probabilities": probabilities,
        "order": order,
        "prediction": class_names[best],
        "confidence": float(probabilities[best]) * 100,
    }


# =========================================================
# 9. HIỂN THỊ THÔNG TIN ĐẶC ĐIỂM BỆNH
# =========================================================

def show_disease_info(class_name):

    info = DISEASE_INFO.get(
        class_key(class_name)
    )

    if not info:

        st.caption(
            "Chưa có thông tin mô tả cho lớp này."
        )

        return

    st.markdown(
        f"### {info['name']}"
    )

    st.markdown(
        f"**Tác nhân thường gặp:** {info['cause']}"
    )

    st.markdown(
        "**Triệu chứng nhận biết:**"
    )

    for symptom in info["symptoms"]:

        st.markdown(
            f"- {symptom}"
        )


# =========================================================
# 10. HIỂN THỊ TOP 3 XÁC SUẤT
# =========================================================

def show_top3_probabilities(result, model_label):

    with st.expander(
        f"📊 Top 3 xác suất - {model_label}",
        expanded=True
    ):

        for rank, index in enumerate(
            result["order"][:3],
            start=1
        ):

            prob = float(
                result["probabilities"][index]
            )

            label = display_name(
                result["class_names"][index]
            )

            render_html(
                f"""
                <div class="probability-row">

                    <div class="probability-label">

                        <span>
                            {rank}. {label}
                        </span>

                        <strong>
                            {prob * 100:.2f}%
                        </strong>

                    </div>

                    <div class="probability-track">

                        <div
                            class="probability-fill"
                            style="width:{prob * 100:.2f}%">
                        </div>

                    </div>

                </div>
                """,
                unsafe_allow_html=True
            )


# =========================================================
# 11. HIỂN THỊ KẾT QUẢ TỪNG MÔ HÌNH
# =========================================================

def show_model_result(model_name, config, image):

    model_label = MODEL_LABELS[model_name]

    if config is None:

        st.warning(
            "Mô hình chưa sẵn sàng hoặc chưa được huấn luyện."
        )

        if model_name in MODEL_ERRORS:

            st.caption(
                MODEL_ERRORS[model_name]
            )

        return None

    try:

        with st.spinner(
            f"{model_label} đang phân tích ảnh..."
        ):

            result = predict_for_model(
                model_name,
                config,
                image
            )

        confidence = result["confidence"]

        predicted_name = display_name(
            result["prediction"]
        )

        # Phân loại mức độ tin cậy

        if confidence >= 80:

            confidence_label = "Tin cậy cao"

        elif confidence >= 50:

            confidence_label = "Tin cậy trung bình"

        else:

            confidence_label = "Cần kiểm tra thêm"

        # Hiển thị thẻ kết quả

        render_html(
            f"""
            <div class="model-card">

                <div class="model-name">
                    ✦ {model_label}
                </div>

                <div class="muted">
                    Kết quả phân tích hoàn tất
                </div>

                <div class="prediction-name">
                    {predicted_name}
                </div>

                <span class="pill">
                    {confidence_label}
                </span>

                <div class="confidence-row">

                    <span>Độ tin cậy</span>

                    <b>{confidence:.2f}%</b>

                </div>

                <div class="meter">

                    <div
                        class="meter-fill"
                        style="width:{max(0, min(confidence, 100)):.2f}%">
                    </div>

                </div>

            </div>
            """,
            unsafe_allow_html=True
        )

        # Top 3 xác suất

        show_top3_probabilities(
            result,
            model_label
        )

        # Đặc điểm bệnh

        with st.expander(
            f"🌿 Đặc điểm bệnh dự đoán - {model_label}"
        ):

            show_disease_info(
                result["prediction"]
            )

        return result

    except Exception as error:

        st.error(
            f"Lỗi khi dự đoán bằng {model_label}: {error}"
        )

        return None


# =========================================================
# 12. KIỂM TRA CÁC MÔ HÌNH
# =========================================================

if not AVAILABLE_MODELS:

    st.error(
        "Chưa tìm thấy mô hình đã huấn luyện. "
        "Kiểm tra FINAL_MODEL_PATH trong config.py."
    )

    for name, message in MODEL_ERRORS.items():

        st.caption(
            f"{MODEL_LABELS[name]}: {message}"
        )

    st.stop()


# =========================================================
# 13. BỐ CỤC CHÍNH: ẢNH ĐẦU VÀO VÀ KẾT QUẢ
# =========================================================

image_col, results_col = st.columns(
    [1, 1.7],
    gap="large"
)


# ---------------------------------------------------------
# CỘT 1: TẢI ẢNH
# ---------------------------------------------------------

with image_col:

    render_html(
        '<div class="section-label">ẢNH ĐẦU VÀO</div>',
        unsafe_allow_html=True
    )

    panel = st.container(border=True)

    with panel:

        render_html(
            '<div class="panel-title">📷 Tải ảnh lá lúa</div>',
            unsafe_allow_html=True
        )

        uploaded_file = st.file_uploader(
            "Chọn ảnh lá lúa",
            type=[
                "jpg",
                "jpeg",
                "png",
                "bmp",
                "webp"
            ],
            label_visibility="collapsed"
        )

        image = None

        if uploaded_file is not None:

            try:

                image = ImageOps.exif_transpose(
                    Image.open(uploaded_file)
                ).convert("RGB")

                preview = image.copy()

                preview.thumbnail(
                    (640, 420)
                )

                st.image(preview)

                render_html(
                    f"""
                    <div class="muted">

                        📄 {uploaded_file.name}

                        <br>

                        Kích thước ảnh:
                        {image.width} × {image.height} px

                    </div>
                    """,
                    unsafe_allow_html=True
                )

            except Exception as error:

                st.error(
                    f"Không thể đọc ảnh tải lên: {error}"
                )

                image = None

        else:

            render_html(
                """
                <div class="info-box">

                    Đưa ảnh lá lúa vào đây để bắt đầu
                    nhận diện bệnh bằng trí tuệ nhân tạo.

                </div>
                """,
                unsafe_allow_html=True
            )

    st.caption(
        "Mẹo: Nên chọn ảnh rõ nét, đủ sáng và tập trung "
        "vào vùng lá có biểu hiện bất thường."
    )


# ---------------------------------------------------------
# CỘT 2: KẾT QUẢ HAI MÔ HÌNH
# ---------------------------------------------------------

with results_col:

    render_html(
        '<div class="section-label">PHÂN TÍCH BẰNG TRÍ TUỆ NHÂN TẠO</div>',
        unsafe_allow_html=True
    )

    mobilenet_col, densenet_col = st.columns(
        2,
        gap="medium"
    )

    mobilenet_result = None
    densenet_result = None

    # MobileNetV2

    with mobilenet_col:

        if image is not None:

            mobilenet_result = show_model_result(
                "mobilenetv2",
                AVAILABLE_MODELS.get("mobilenetv2"),
                image
            )

        else:

            render_html(
                """
                <div class="model-card">

                    <div class="model-name">
                        ✦ MobileNetV2
                    </div>

                    <div class="muted">
                        Kết quả sẽ hiển thị sau khi tải ảnh.
                    </div>

                </div>
                """,
                unsafe_allow_html=True
            )

    # DenseNet121

    with densenet_col:

        if image is not None:

            densenet_result = show_model_result(
                "densenet121",
                AVAILABLE_MODELS.get("densenet121"),
                image
            )

        else:

            render_html(
                """
                <div class="model-card">

                    <div class="model-name">
                        ✦ DenseNet121
                    </div>

                    <div class="muted">
                        Kết quả sẽ hiển thị sau khi tải ảnh.
                    </div>

                </div>
                """,
                unsafe_allow_html=True
            )


# =========================================================
# 14. ĐỐI CHIẾU KẾT QUẢ HAI MÔ HÌNH
# =========================================================

st.markdown("---")

st.markdown(
    "## 📊 Đối chiếu kết quả hai mô hình"
)

if image is None:

    render_html(
        """
        <div class="compare-box">

            Tải ảnh lên để xem mức độ thống nhất
            giữa hai mô hình.

        </div>
        """,
        unsafe_allow_html=True
    )

elif (
    mobilenet_result is not None
    and densenet_result is not None
):

    same_prediction = (
        class_key(mobilenet_result["prediction"])
        ==
        class_key(densenet_result["prediction"])
    )

    comparison_a, comparison_b, comparison_c = st.columns(3)

    comparison_a.metric(
        "MobileNetV2",
        f'{mobilenet_result["confidence"]:.2f}%'
    )

    comparison_b.metric(
        "DenseNet121",
        f'{densenet_result["confidence"]:.2f}%'
    )

    comparison_c.metric(
        "Mức độ thống nhất",
        "Trùng khớp" if same_prediction else "Khác nhau"
    )

    if same_prediction:

        st.success(
            "Hai mô hình cùng dự đoán: "
            f"**{display_name(mobilenet_result['prediction'])}**."
        )

    else:

        st.warning(
            "Hai mô hình đưa ra dự đoán khác nhau. "
            "Nên kiểm tra kỹ ảnh và triệu chứng thực tế "
            "trước khi đưa ra kết luận."
        )

else:

    st.info(
        "Chưa đủ kết quả từ cả hai mô hình để thực hiện đối chiếu."
    )


# =========================================================
# 15. CHÂN TRANG
# =========================================================

st.markdown("---")

st.caption(
    "Rice Leaf Disease Classification | "
    "MobileNetV2 + DenseNet121 Transfer Learning. "
    "Kết quả AI mang tính tham khảo, "
    "không thay thế chẩn đoán chuyên môn ngoài đồng ruộng."
)
