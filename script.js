const API_URL = "https://oral-cancer-ai-0g8i.onrender.com/predict";
const MAX_IMAGE_SIZE_BYTES = 10 * 1024 * 1024;
const ALLOWED_MIME_TYPES = new Set([
    "image/jpeg",
    "image/png",
    "image/webp",
    "image/bmp",
]);
const ALLOWED_EXTENSIONS = /\.(jpe?g|png|webp|bmp)$/i;

const imageInput = document.getElementById("imageInput");
const checkBtn = document.getElementById("checkBtn");
const preview = document.getElementById("preview");
const resultDiv = document.getElementById("result");
const suggestionsDiv = document.getElementById("suggestions");
const statusMessage = document.getElementById("statusMessage");

function setStatus(message, type) {
    if (!statusMessage) {
        return;
    }
    if (!message) {
        statusMessage.textContent = "";
        statusMessage.className = "status-message";
        return;
    }
    statusMessage.textContent = message;
    statusMessage.className = `status-message ${type}`;
}

function clearResults() {
    resultDiv.style.display = "none";
    resultDiv.textContent = "";
    suggestionsDiv.style.display = "none";
    suggestionsDiv.textContent = "";
}

function validateSelectedFile(file) {
    if (!file) {
        return "Please select an image file first.";
    }
    const hasAllowedMime = file.type && ALLOWED_MIME_TYPES.has(file.type.toLowerCase());
    const hasAllowedExt = ALLOWED_EXTENSIONS.test(file.name || "");
    if (!hasAllowedMime && !hasAllowedExt) {
        return "Unsupported file format. Please upload a JPG, PNG, WEBP, or BMP image.";
    }
    if (file.size === 0) {
        return "The selected file is empty. Please choose a valid image.";
    }
    if (file.size > MAX_IMAGE_SIZE_BYTES) {
        return "Image size exceeds the 10 MB limit. Please select a smaller file.";
    }
    return "";
}

function buildSuggestionContent(upperLabel) {
    if (upperLabel.includes("LEUKOPLAKIA")) {
        return {
            heading: "Potentially Malignant Disorder Detected (Leukoplakia)",
            headingClass: "risk-moderate",
            items: [
                "Leukoplakia is a potentially precancerous condition and is not harmless.",
                "Schedule a prompt clinical evaluation with a dentist, oral medicine specialist, or ENT doctor.",
                "Avoid all tobacco, betel nut/areca products, and alcohol, and monitor any changes in size, color, or texture.",
            ],
        };
    }

    const isNonCancer =
        upperLabel.includes("NON-CANCER") ||
        upperLabel.includes("NON CANCER") ||
        upperLabel.includes("BENIGN") ||
        upperLabel.includes("NORMAL") ||
        upperLabel.includes("HEALTHY");

    if (!isNonCancer && (upperLabel.includes("CANCER") || upperLabel.includes("MALIGNANT"))) {
        return {
            heading: "High-Concern Finding Detected",
            headingClass: "risk-high",
            items: [
                "Consult an ENT specialist, oral surgeon, or oncologist promptly for clinical examination.",
                "This AI output is not a medical diagnosis—only a clinician and biopsy can confirm or rule out cancer.",
                "Avoid tobacco and alcohol while awaiting professional evaluation.",
            ],
        };
    }

    if (isNonCancer) {
        return {
            heading: "No Malignant Pattern Identified (Not a Medical Clearance)",
            headingClass: "risk-low",
            items: [
                "A non-cancer or benign AI prediction does not prove that cancer is absent.",
                "Consult a doctor or dentist if ulcers, patches, bleeding, or pain persist for more than 14 days.",
                "Maintain good oral hygiene and regular dental checkups.",
            ],
        };
    }

    return {
        heading: "Uncertain Result — Clinical Review Advised",
        headingClass: "risk-uncertain",
        items: [
            "Upload a clearer, well-lit image focused on the area of concern.",
            "Consult a qualified healthcare professional for proper visual and clinical assessment.",
        ],
    };
}

function renderPredictionResult(label, confidence) {
    resultDiv.textContent = "";

    const title = document.createElement("h3");
    title.textContent = "Preliminary Screening Output";
    resultDiv.appendChild(title);

    const predLine = document.createElement("p");
    const predStrong = document.createElement("strong");
    predStrong.textContent = "Model Prediction: ";
    predLine.appendChild(predStrong);
    predLine.appendChild(document.createTextNode(label));
    resultDiv.appendChild(predLine);

    const confLine = document.createElement("p");
    const confStrong = document.createElement("strong");
    confStrong.textContent = "Model Classification Confidence: ";
    confLine.appendChild(confStrong);
    confLine.appendChild(document.createTextNode(`${confidence.toFixed(2)}%`));
    resultDiv.appendChild(confLine);

    const confNote = document.createElement("p");
    confNote.className = "confidence-note";
    confNote.textContent =
        "Note: Model confidence indicates pattern similarity to training examples—it is not the probability that a patient has or does not have cancer.";
    resultDiv.appendChild(confNote);

    resultDiv.style.display = "block";
}

function renderSuggestions(upperLabel) {
    const config = buildSuggestionContent(upperLabel);
    suggestionsDiv.textContent = "";

    const heading = document.createElement("h3");
    heading.className = config.headingClass;
    heading.textContent = config.heading;
    suggestionsDiv.appendChild(heading);

    const list = document.createElement("ul");
    for (const itemText of config.items) {
        const li = document.createElement("li");
        li.textContent = itemText;
        list.appendChild(li);
    }
    suggestionsDiv.appendChild(list);

    suggestionsDiv.style.display = "block";
}

/* IMAGE PREVIEW & VALIDATION */

imageInput.addEventListener("change", function () {
    clearResults();
    preview.textContent = "";

    const file = this.files[0];
    if (!file) {
        setStatus("", "");
        checkBtn.disabled = true;
        return;
    }

    const validationError = validateSelectedFile(file);
    if (validationError) {
        setStatus(validationError, "error");
        checkBtn.disabled = true;
        return;
    }

    setStatus("", "");
    const reader = new FileReader();
    reader.onload = function (e) {
        const img = document.createElement("img");
        img.src = String(e.target.result || "");
        img.alt = "Uploaded oral cavity preview";
        preview.textContent = "";
        preview.appendChild(img);
    };
    reader.readAsDataURL(file);
    checkBtn.disabled = false;
});

/* AI PREDICTION */

checkBtn.addEventListener("click", async function () {
    const file = imageInput.files[0];
    const validationError = validateSelectedFile(file);
    if (validationError) {
        setStatus(validationError, "error");
        checkBtn.disabled = true;
        return;
    }

    const formData = new FormData();
    formData.append("file", file);

    clearResults();
    setStatus("Analyzing image using the AI screening model...", "loading");
    checkBtn.disabled = true;
    imageInput.disabled = true;
    const originalBtnText = checkBtn.textContent;
    checkBtn.textContent = "Analyzing...";

    try {
        const res = await fetch(API_URL, {
            method: "POST",
            body: formData,
        });

        let data = null;
        try {
            data = await res.json();
        } catch {
            throw new Error(`Unexpected server response (HTTP ${res.status}).`);
        }

        if (!res.ok) {
            const errMsg =
                data && typeof data.error === "string"
                    ? data.error
                    : `Prediction failed with HTTP ${res.status}.`;
            throw new Error(errMsg);
        }

        if (!data || typeof data.label !== "string" || !data.label.trim()) {
            throw new Error("Invalid prediction response: missing classification label.");
        }

        const rawConfidence = Number(data.confidence);
        if (!Number.isFinite(rawConfidence) || rawConfidence < 0 || rawConfidence > 100) {
            throw new Error("Invalid prediction response: confidence value out of range.");
        }

        const normalizedLabel = data.label.trim().toUpperCase();
        setStatus("", "");
        renderPredictionResult(normalizedLabel, rawConfidence);
        renderSuggestions(normalizedLabel);
    } catch (error) {
        clearResults();
        const message =
            error instanceof Error && error.message
                ? error.message
                : "Error while predicting image. Please try again.";
        setStatus(message, "error");
        console.error(error);
    } finally {
        checkBtn.textContent = originalBtnText;
        imageInput.disabled = false;
        checkBtn.disabled = !imageInput.files[0];
    }
});
