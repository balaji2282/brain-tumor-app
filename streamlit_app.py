import os, urllib.request, cv2, numpy as np, tensorflow as tf, streamlit as st

# CHANGE THIS to your GitHub username/repository
REPO = "YOUR_USERNAME/brain-tumor-app"
BASE = f"https://github.com/{REPO}/releases/download/v1/"
NAMES = ["glioma", "meningioma", "notumor", "pituitary"]
INFO = {
    "glioma": ("Glioma", "A tumor that starts in the supporting (glial) cells."),
    "meningioma": ("Meningioma", "A tumor in the covering layers around the brain."),
    "pituitary": ("Pituitary tumor", "A tumor of a small gland at the base of the brain."),
    "notumor": ("No tumor pattern found", "The model did not see a tumor pattern."),
}

st.set_page_config(page_title="Brain Tumor MRI Analysis", page_icon="🧠", layout="wide")

@st.cache_resource(show_spinner="Loading models (first time is slow)…")
def load():
    for f in ["efficientnet_v2.keras", "unet.keras"]:
        if not os.path.exists(f):
            urllib.request.urlretrieve(BASE + f, f + ".part")
            os.replace(f + ".part", f)
    clf = tf.keras.models.load_model("efficientnet_v2.keras", compile=False)
    seg = tf.keras.models.load_model("unet.keras", compile=False)
    cam = tf.keras.Model(clf.inputs, [clf.get_layer("top_activation").output, clf.outputs[0]])
    return seg, cam

st.title("🧠 Brain Tumor MRI Analysis")
st.caption("Deep learning with explainable AI · Student project, not for medical diagnosis")
file = st.file_uploader("Upload a brain MRI image", type=["jpg", "jpeg", "png", "tif"])
if not file:
    st.info("Upload an image to see the result.")
    st.stop()

bgr = cv2.imdecode(np.frombuffer(file.getvalue(), np.uint8), cv2.IMREAD_COLOR)
if bgr is None:
    st.error("This file could not be read as an image.")
    st.stop()

seg, cam = load()
big = cv2.resize(bgr, (256, 256))
rgb = big[..., ::-1]
small = cv2.cvtColor(cv2.resize(bgr, (224, 224)), cv2.COLOR_BGR2RGB)

with tf.GradientTape() as tape:
    features, preds = cam(tf.constant(small[None], tf.float32), training=False)
    k = int(tf.argmax(preds[0]))
    score = preds[:, k]
w = tf.reduce_mean(tape.gradient(score, features), axis=(0, 1, 2))
heat = tf.nn.relu(tf.reduce_sum(features[0] * w, axis=-1)).numpy()
heat = cv2.resize(heat / (heat.max() + 1e-8), (256, 256))
color = cv2.applyColorMap(np.uint8(255 * heat), cv2.COLORMAP_JET)[..., ::-1]
overlay = np.uint8(0.6 * rgb + 0.4 * color)

name, text = INFO[NAMES[k]]
conf = float(preds[0, k])
left, right = st.columns(2)
with left:
    (st.success if NAMES[k] == "notumor" else st.error)(f"### {name}\n{text}")
    st.metric("Model confidence", f"{conf * 100:.1f}%")
    if conf < 0.7:
        st.warning("The model is not sure about this image.")
with right:
    st.write("**All chances**")
    for n, p in zip(NAMES, preds[0].numpy()):
        st.progress(float(p), text=f"{INFO[n][0]}: {p * 100:.1f}%")

mask = np.zeros((256, 256), bool)
if NAMES[k] != "notumor":
    mask = seg.predict(big[None], verbose=0)[0, ..., 0] > 0.5
marked = rgb.copy()
marked[mask] = (0.5 * marked[mask] + 0.5 * np.array([255, 255, 0])).astype("uint8")

c1, c2, c3 = st.columns(3)
c1.image(rgb, caption="1. Your MRI")
c2.image(overlay, caption="2. Red/yellow: what influenced the result")
c3.image(marked, caption="3. Yellow: predicted tumor area" if mask.any() else "3. No tumor area marked")
st.info("The result can be wrong. A doctor must confirm any real scan.")
