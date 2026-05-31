const imageInput = document.getElementById("imageInput");
const checkBtn = document.getElementById("checkBtn");
const preview = document.getElementById("preview");
const resultDiv = document.getElementById("result");
const suggestionsDiv = document.getElementById("suggestions");

/* IMAGE PREVIEW */

imageInput.addEventListener("change", function(){

    const file = this.files[0];

    if(file){

        const reader = new FileReader();

        reader.onload = function(e){

            preview.innerHTML = `
                <img src="${e.target.result}">
            `;
        };

        reader.readAsDataURL(file);

        checkBtn.disabled = false;
    }
});

/* AI PREDICTION */

checkBtn.addEventListener("click", function(){

    const file = imageInput.files[0];

    const formData = new FormData();

    formData.append("file", file);

    resultDiv.style.display = "block";

    resultDiv.innerHTML = "Analyzing image using AI model...";

    suggestionsDiv.style.display = "none";

    fetch("https://oral-cancer-ai-0g8i.onrender.com/predict",{

        method:"POST",
        body:formData

    })

    .then(res => res.json())

    .then(data => {

        const label = (data.label || "Unknown").toUpperCase();

        const confidence = data.confidence || 0;

        resultDiv.innerHTML = `
            <h3>Prediction Result</h3>

            <p><b>Prediction:</b> ${label}</p>

            <p><b>Confidence:</b> ${confidence}%</p>
        `;

        let suggestionHTML = "";

        if(label.includes("CANCER") || label.includes("MALIGNANT")){

            suggestionHTML = `
                <h3 style="color:#c62828;">⚠️ High Risk Detected</h3>

                <ul>
                    <li>Consult an ENT specialist immediately.</li>
                    <li>Avoid tobacco and smoking.</li>
                    <li>Schedule oral screening tests.</li>
                </ul>
            `;
        }

        else if(
            label.includes("NON") ||
            label.includes("BENIGN") ||
            label.includes("LEUKOPLAKIA")
        ){

            suggestionHTML = `
                <h3 style="color:#2e7d32;">🟢 Low Risk</h3>

                <ul>
                    <li>Maintain oral hygiene.</li>
                    <li>Monitor symptoms regularly.</li>
                    <li>Consult doctor if symptoms persist.</li>
                </ul>
            `;
        }

        else{

            suggestionHTML = `
                <h3 style="color:#ff8f00;">🟡 Uncertain Result</h3>

                <ul>
                    <li>Upload a clearer image.</li>
                    <li>Consult a healthcare professional.</li>
                </ul>
            `;
        }

        suggestionsDiv.innerHTML = suggestionHTML;

        suggestionsDiv.style.display = "block";

    })

    .catch(error => {

        resultDiv.innerHTML = "Error while predicting image.";

        console.error(error);

    });

});