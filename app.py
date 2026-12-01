from contextlib import nullcontext
from pathlib import Path

import cv2
import numpy as np
try:
    import streamlit as st
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError(
        "Streamlit is required to run this app. Install it with: python -m pip install streamlit"
    ) from exc
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18
from torchvision.models.segmentation import deeplabv3_resnet50


HEIGHT, WIDTH = 128, 800
CLASSES = ["defect_a", "defect_b", "defect_c", "defect_d"]
THRESHOLDS = [0.075, 0.10, 0.15, 0.20]
MIN_AREAS = [64, 128, 64, 512]
WEIGHTS = {"candidate": 0.65, "baseline": 0.20, "unet": 0.15}
MODEL_FILES = {
    "candidate": "deeplabv3_pairwise_candidate_v4.pth",
    "baseline": "deeplabv3_resnet50_best.pth",
    "unet": "pretrained_unet_best.pth",
}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class DeepLabV3Gray(nn.Module):
    def __init__(self, out_channels=4):
        super().__init__()
        self.net = deeplabv3_resnet50(weights=None, weights_backbone=None)
        self.net.classifier[-1] = nn.Conv2d(256, out_channels, 1)
        self.net.aux_classifier = None
        self.register_buffer("imagenet_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("imagenet_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        x = x.repeat(1, 3, 1, 1)
        x = (x - self.imagenet_mean) / self.imagenet_std
        return self.net(x)["out"]


class DecoderBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch + skip_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.block(torch.cat([x, skip], dim=1))


class PretrainedUNet(nn.Module):
    def __init__(self, out_channels=4):
        super().__init__()
        encoder = resnet18(weights=None)
        self.conv1, self.bn1, self.relu = encoder.conv1, encoder.bn1, encoder.relu
        self.maxpool = encoder.maxpool
        self.layer1, self.layer2 = encoder.layer1, encoder.layer2
        self.layer3, self.layer4 = encoder.layer3, encoder.layer4
        self.d4 = DecoderBlock(512, 256, 256)
        self.d3 = DecoderBlock(256, 128, 128)
        self.d2 = DecoderBlock(128, 64, 64)
        self.d1 = DecoderBlock(64, 64, 32)
        self.out = nn.Conv2d(32, out_channels, 1)
        self.register_buffer("imagenet_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("imagenet_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        size = x.shape[-2:]
        x = x.repeat(1, 3, 1, 1)
        x = (x - self.imagenet_mean) / self.imagenet_std
        s1 = self.relu(self.bn1(self.conv1(x)))
        s2 = self.layer1(self.maxpool(s1))
        s3 = self.layer2(s2)
        s4 = self.layer3(s3)
        bottleneck = self.layer4(s4)
        x = self.d4(bottleneck, s4)
        x = self.d3(x, s3)
        x = self.d2(x, s2)
        x = self.d1(x, s1)
        x = F.interpolate(x, size=size, mode="bilinear", align_corners=False)
        return self.out(x)


@st.cache_resource(show_spinner="Loading trained models...")
def load_models():
    model_dir = Path(__file__).resolve().parent / "models"
    missing = [filename for filename in MODEL_FILES.values() if not (model_dir / filename).is_file()]
    if missing:
        raise FileNotFoundError("Missing checkpoint files in models/: " + ", ".join(missing))

    loaded = {}
    for name, filename in MODEL_FILES.items():
        model = PretrainedUNet() if name == "unet" else DeepLabV3Gray()
        state = torch.load(model_dir / filename, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        loaded[name] = model.to(DEVICE).eval()
    return loaded


def read_image(uploaded_file):
    raw = np.frombuffer(uploaded_file.getvalue(), dtype=np.uint8)
    image = cv2.imdecode(raw, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError("Unable to read the uploaded image.")
    return image


def prepare_image(image):
    if image.shape != (HEIGHT, WIDTH):
        image = cv2.resize(image, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
    x = np.ascontiguousarray(image.astype(np.float32) / 255.0)
    return torch.from_numpy(x[None, None]).to(DEVICE)


@torch.inference_mode()
def predict(models, image):
    x = prepare_image(image)
    result = None
    context = torch.amp.autocast("cuda") if DEVICE.type == "cuda" else nullcontext()

    for name, weight in WEIGHTS.items():
        model = models[name]
        with context:
            p = torch.sigmoid(model(x)).float()
            ph = torch.sigmoid(model(torch.flip(x, dims=[-1]))).float()
            ph = torch.flip(ph, dims=[-1])
            pv = torch.sigmoid(model(torch.flip(x, dims=[-2]))).float()
            pv = torch.flip(pv, dims=[-2])
            phv = torch.sigmoid(model(torch.flip(x, dims=[-2, -1]))).float()
            phv = torch.flip(phv, dims=[-2, -1])

        averaged = 0.25 * (p + ph + pv + phv)
        term = averaged * weight
        result = term if result is None else result + term

    probs = result[0].cpu().numpy()
    masks = []
    for i, probability in enumerate(probs):
        if image.shape != (HEIGHT, WIDTH):
            probability = cv2.resize(
                probability, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR
            )
        mask = np.ascontiguousarray((probability >= THRESHOLDS[i]).astype(np.uint8))
        if int(mask.sum()) < MIN_AREAS[i]:
            mask[:] = 0
        masks.append(mask)
    return np.stack(masks)


def make_overlay(image, masks):
    overlay = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    colors = [(230, 70, 70), (65, 155, 230), (240, 185, 70), (65, 185, 115)]
    for i, color in enumerate(colors):
        selected = masks[i].astype(bool)
        overlay[selected] = (
            0.55 * overlay[selected] + 0.45 * np.asarray(color)
        ).astype(np.uint8)
    return overlay


st.set_page_config(
    page_title="SurfaceGuard AI",
    page_icon="SG",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&family=Rajdhani:wght@600;700&display=swap');
    :html, body, [class*="css"] { font-family: "Manrope", sans-serif; }
    .stApp {
        background: radial-gradient(circle at 92% 8%, rgba(99,102,241,.12), transparent 22rem),
                    radial-gradient(circle at 8% 72%, rgba(34,211,238,.06), transparent 18rem),
                    #090b12;
        color: #f7f8ff;
    }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #10131f 0%, #0b0d15 100%);
        border-right: 1px solid rgba(154,164,210,.10);
    }
    [data-testid="stSidebar"] > div { padding-top: 1.2rem; }
    .block-container { max-width: 1480px; padding-top: 1.4rem; padding-bottom: 3rem; }
    h1, h2, h3 { color: #f8f9ff; letter-spacing: -.03em; }
    .brand { display: flex; align-items: center; gap: 12px; margin-bottom: 1.4rem; }
    .brand-mark {
        width: 42px; height: 42px; display: grid; place-items: center;
        border-radius: 12px; color: white; font-family: "Rajdhani"; font-size: 18px;
        background: linear-gradient(135deg,#6d5dfc,#36d9ee);
        box-shadow: 0 0 24px rgba(109,93,252,.28);
    }
    .brand-name { font-family: "Rajdhani"; font-size: 20px; font-weight: 700; }
    .brand-name span { color: #747cff; }
    .nav-item {
        color: #aeb4c8; padding: 11px 12px; margin: 4px 0;
        border-radius: 10px; font-size: 14px;
    }
    .nav-item.active {
        color: white;
        background: linear-gradient(90deg,rgba(109,93,252,.20),rgba(109,93,252,.04));
        border: 1px solid rgba(122,112,255,.14);
    }
    .topbar { display:flex; align-items:center; justify-content:space-between; margin-bottom:16px; }
    .eyebrow {
        color:#868da3; text-transform:uppercase; letter-spacing:.16em;
        font-family:"Rajdhani"; font-size:12px; font-weight:700;
    }
    .system-chip {
        display:inline-flex; align-items:center; gap:8px; padding:8px 12px;
        border-radius:999px; border:1px solid rgba(97,230,177,.16);
        background:rgba(97,230,177,.06); color:#78dfb5; font-size:12px; font-weight:700;
    }
    .system-chip::before {
        content:""; width:7px; height:7px; border-radius:50%;
        background:#61e6b1; box-shadow:0 0 12px #61e6b1;
    }
    .hero {
        padding:24px 28px; border:1px solid rgba(154,164,210,.10); border-radius:18px;
        background:linear-gradient(135deg,rgba(109,93,252,.10),transparent 48%),
                   linear-gradient(180deg,rgba(20,23,36,.96),rgba(13,15,24,.96));
        margin-bottom:18px;
    }
    .hero h1 { font-family:"Rajdhani"; font-size:38px; margin:4px 0 7px; }
    .hero p { color:#9da4b8; margin:0; max-width:680px; }
    .panel {
        border:1px solid rgba(154,164,210,.10); background:rgba(18,21,33,.92);
        border-radius:16px; padding:18px;
    }
    .panel-title {
        display:flex; align-items:center; justify-content:space-between;
        margin-bottom:12px; color:#eef0ff; font-size:14px; font-weight:800;
    }
    .panel-title small { color:#777e94; font-size:11px; }
    [data-testid="stFileUploader"] {
        background:linear-gradient(135deg,rgba(109,93,252,.07),rgba(54,217,238,.03));
        border:1px dashed rgba(142,150,190,.28); border-radius:14px; padding:20px;
    }
    [data-testid="stFileUploader"] section { border:0; background:transparent; padding:0; }
    [data-testid="stFileUploaderDropzone"] { border:0; background:transparent; }
    [data-testid="stFileUploaderDropzone"] button,
    .stButton > button, [data-testid="stDownloadButton"] > button {
        border-radius:10px; border:1px solid rgba(154,164,210,.14);
        background:rgba(255,255,255,.035); color:#edf0ff; height:44px; font-weight:700;
    }
    .stButton > button[kind="primary"] {
        border:0; background:linear-gradient(135deg,#6556ed,#7c6cff);
        box-shadow:0 10px 28px rgba(101,86,237,.25);
    }
    [data-testid="stImage"] {
        border-radius:12px; overflow:hidden;
        border:1px solid rgba(154,164,210,.08); background:#080a10;
    }
    .metric-row { display:grid; grid-template-columns:repeat(3,1fr); gap:12px; margin:14px 0; }
    .metric-card {
        border:1px solid rgba(154,164,210,.10); border-radius:12px;
        background:rgba(255,255,255,.025); padding:14px;
    }
    .metric-card small {
        color:#858da3; text-transform:uppercase; letter-spacing:.08em; font-size:10px;
    }
    .metric-card strong {
        display:block; margin-top:5px; color:#f5f7ff;
        font-family:"Rajdhani"; font-size:25px;
    }
    .defect-card {
        border:1px solid rgba(154,164,210,.10);
        background:linear-gradient(180deg,rgba(255,255,255,.035),rgba(255,255,255,.012));
        border-radius:14px; padding:12px; margin-bottom:12px;
    }
    .defect-head { display:flex; align-items:center; justify-content:space-between; }
    .defect-name { display:flex; align-items:center; gap:8px; color:#f2f4ff; font-size:13px; font-weight:800; }
    .defect-dot { width:8px; height:8px; border-radius:50%; }
    .defect-count { color:#9aa1b6; font-family:"Rajdhani"; font-size:13px; }
    [data-testid="stAlert"] { border-radius:12px; border:1px solid rgba(154,164,210,.10); }
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown(
        '<div class="brand"><div class="brand-mark">SG</div>'
        '<div class="brand-name">SURFACE<span>GUARD</span></div></div>'
        '<div class="nav-item active">⌂ &nbsp; Inspection Lab</div>',

        unsafe_allow_html=True,
    )

st.markdown(
    '<div class="topbar"><div class="eyebrow">Surface analysis / Inspection lab</div>'
    '<div class="system-chip">AI ENGINE ONLINE</div></div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="hero"><div class="eyebrow">Defect intelligence</div>'
    '<h1>SurfaceGuard AI</h1>'
    '<p>Upload a surface scan and run a multi-model segmentation pass to locate possible defects.</p></div>',
    unsafe_allow_html=True,
)

uploaded = st.file_uploader(
    "Select an industrial surface image",
    type=["jpg", "jpeg", "png"],
    help="JPG or PNG. Images are resized internally for model inference.",
)

if "result_image_id" not in st.session_state:
    st.session_state.result_image_id = None
if "result_masks" not in st.session_state:
    st.session_state.result_masks = None

if uploaded is not None:
    try:
        image = read_image(uploaded)
        if st.session_state.result_image_id != uploaded.name:
            st.session_state.result_image_id = None
            st.session_state.result_masks = None

        left, right = st.columns([1.12, 1], gap="large")
        with left:
            st.markdown('<div class="panel"><div class="panel-title">SOURCE IMAGE <small>LIVE INPUT</small></div>', unsafe_allow_html=True)
            st.image(image, use_container_width=True, clamp=True)
            if st.button("RUN DEFECT SCAN", type="primary", use_container_width=True):
                with st.spinner("Running ensemble segmentation..."):
                    st.session_state.result_masks = predict(load_models(), image)
                    st.session_state.result_image_id = uploaded.name
            st.markdown("</div>", unsafe_allow_html=True)

        with right:
            st.markdown('<div class="panel"><div class="panel-title">SCAN OUTPUT <small>SEGMENTATION MAP</small></div>', unsafe_allow_html=True)
            if st.session_state.result_masks is not None:
                result_masks = st.session_state.result_masks
                overlay = make_overlay(image, result_masks)
                st.image(overlay, use_container_width=True, clamp=True)
                defect_pixels = [int(mask.sum()) for mask in result_masks]
                detected_count = sum(count > 0 for count in defect_pixels)
                st.markdown(
                    '<div class="metric-row">'
                    f'<div class="metric-card"><small>Detected classes</small><strong>{detected_count}/4</strong></div>'
                    f'<div class="metric-card"><small>Total pixels</small><strong>{sum(defect_pixels):,}</strong></div>'
                    f'<div class="metric-card"><small>Engine</small><strong>ENSEMBLE</strong></div>'
                    '</div>',
                    unsafe_allow_html=True,
                )
                success, encoded = cv2.imencode(".png", cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
                if success:
                    st.download_button("DOWNLOAD OVERLAY", encoded.tobytes(), "surfaceguard_scan.png", "image/png", use_container_width=True)
            else:
                st.markdown(
                    '<div style="height:330px;display:grid;place-items:center;text-align:center;color:#737b91;'
                    'border:1px solid rgba(154,164,210,.08);border-radius:12px;">'
                    '<div><div style="font-size:34px;opacity:.42">◈</div><b>Awaiting scan</b>'
                    '<br><small>Run the inspection to generate a map</small></div></div>',
                    unsafe_allow_html=True,
                )
            st.markdown("</div>", unsafe_allow_html=True)

        if st.session_state.result_masks is not None:
            result_masks = st.session_state.result_masks
            st.markdown('<br><div class="eyebrow">Defect class analysis</div>', unsafe_allow_html=True)
            columns = st.columns(4)
            card_colors = ["#e64646", "#419be6", "#f0b946", "#41b973"]
            for i, (name, color) in enumerate(zip(CLASSES, card_colors)):
                with columns[i]:
                    pixel_count = int(result_masks[i].sum())
                    st.markdown(
                        '<div class="defect-card"><div class="defect-head">'
                        f'<div class="defect-name"><span class="defect-dot" style="background:{color};box-shadow:0 0 10px {color}"></span>{name.upper()}</div>'
                        f'<div class="defect-count">{pixel_count:,} PX</div></div></div>',
                        unsafe_allow_html=True,
                    )
                    st.image(result_masks[i] * 255, clamp=True, use_container_width=True)
            if not result_masks.any():
                st.info("No defect regions detected using the current settings.")
            st.caption("Model predictions are for demonstration and require human review before operational decisions.")
    except (FileNotFoundError, ValueError, RuntimeError) as error:
        st.error(str(error))
