// ========================================
// FACEGUARD AI - FRONTEND JAVASCRIPT
// ========================================

// Backend API address
const API_URL = "http://127.0.0.1:5000/api/detect";

let selectedImage = null;
let lastReport = null;
let toastTimer;


// ========================================
// 1. MOBILE NAVIGATION
// ========================================

function toggleMenu() {
    document.getElementById("navLinks").classList.toggle("active");
}

document.querySelectorAll("#navLinks a").forEach(link => {
    link.addEventListener("click", () => {
        document.getElementById("navLinks").classList.remove("active");
    });
});


// ========================================
// 2. NOTIFICATION MESSAGE
// ========================================

function showToast(message) {
    const toast = document.getElementById("toast");

    toast.textContent = message;
    toast.classList.add("show");

    clearTimeout(toastTimer);

    toastTimer = setTimeout(() => {
        toast.classList.remove("show");
    }, 3000);
}


// ========================================
// 3. IMAGE UPLOAD AND PREVIEW
// ========================================

const imageInput = document.getElementById("imageInput");
const imagePreview = document.getElementById("imagePreview");
const analyzeBtn = document.getElementById("analyzeBtn");

imageInput.addEventListener("change", function () {

    const file = this.files[0];

    if (!file) return;

    if (!file.type.startsWith("image/")) {
        showToast("Please select a valid image.");
        this.value = "";
        return;
    }

    if (file.size > 10 * 1024 * 1024) {
        showToast("Image size must be below 10 MB.");
        this.value = "";
        return;
    }

    if (!["image/jpeg", "image/png"].includes(file.type)) {
        showToast("Only JPG and PNG images are supported.");
        this.value = "";
        return;
    }

    selectedImage = file;

    const imageURL = URL.createObjectURL(file);

    imagePreview.src = imageURL;
    imagePreview.hidden = false;

    document.getElementById("imageName").textContent =
        "Selected: " + file.name;

    analyzeBtn.disabled = false;

    document.getElementById("resultCard").hidden = true;

    showToast("Image uploaded successfully.");
});


// ========================================
// 4. IMAGE DRAG AND DROP
// ========================================

const uploadArea = document.querySelector(".upload-area");

uploadArea.addEventListener("dragover", event => {
    event.preventDefault();
    uploadArea.style.borderColor = "#20c6df";
});

uploadArea.addEventListener("dragleave", () => {
    uploadArea.style.borderColor = "";
});

uploadArea.addEventListener("drop", event => {

    event.preventDefault();
    uploadArea.style.borderColor = "";

    const file = event.dataTransfer.files[0];

    if (!file) return;

    const transfer = new DataTransfer();
    transfer.items.add(file);

    imageInput.files = transfer.files;

    imageInput.dispatchEvent(new Event("change"));
});


// ========================================
// 5. VIDEO PREVIEW
// ========================================

const videoInput = document.getElementById("videoInput");
const videoPreview = document.getElementById("videoPreview");

videoInput.addEventListener("change", function () {

    const file = this.files[0];

    if (!file) return;

    const allowedTypes = [
        "video/mp4",
        "video/quicktime",
        "video/x-msvideo"
    ];

    if (!allowedTypes.includes(file.type)) {
        showToast("Please select an MP4, MOV or AVI video.");
        this.value = "";
        return;
    }

    if (file.size > 50 * 1024 * 1024) {
        showToast("Video size must be below 50 MB.");
        this.value = "";
        return;
    }

    videoPreview.src = URL.createObjectURL(file);
    videoPreview.hidden = false;

    document.getElementById("videoName").textContent =
        "Selected: " + file.name;

    showToast("Video preview ready.");
});


// ========================================
// 6. AI IMAGE ANALYSIS
// ========================================

analyzeBtn.addEventListener("click", async function () {

    if (!selectedImage) {
        showToast("Please upload an image first.");
        return;
    }

    const loading = document.getElementById("loading");
    const resultCard = document.getElementById("resultCard");

    analyzeBtn.disabled = true;
    loading.hidden = false;
    resultCard.hidden = true;

    const formData = new FormData();

    formData.append("image", selectedImage);

    const startTime = performance.now();

    try {

        const response = await fetch(API_URL, {
            method: "POST",
            body: formData
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.message || data.error ||
                            "Image analysis failed.");
        }

        const processingTime =
            ((performance.now() - startTime) / 1000).toFixed(2);

        lastReport = {
            filename: selectedImage.name,
            response: data,
            processingTime: processingTime,
            date: new Date().toLocaleString()
        };

        displayResult(lastReport);

        saveHistory(lastReport);

        showToast("Backend response received successfully.");

    } catch (error) {

        showToast(error.message || "Unable to connect to backend.");

        resultCard.hidden = true;

    } finally {

        loading.hidden = true;
        analyzeBtn.disabled = !selectedImage;
    }
});


// ========================================
// 7. DISPLAY ACTUAL BACKEND RESPONSE
// ========================================

function displayResult(report) {

    const resultCard = document.getElementById("resultCard");

    const status = document.getElementById("resultStatus");

    const message = document.getElementById("resultMessage");

    const time = document.getElementById("resultTime");

    const data = report.response;

    // Adapt these field names to your trained model's API response.
    const prediction =
        data.prediction || data.result || data.label || "";

    if (prediction) {

        status.textContent = prediction.toString().toUpperCase();

    } else {

        status.textContent = "PROCESSING RESPONSE RECEIVED";

    }

    message.textContent =
        data.message || data.error || "Backend response received. " +
        "A trained model prediction is required for a real/spoof classification.";

    time.textContent =
        "Processing time: " + report.processingTime + " seconds";

    resultCard.hidden = false;

    resultCard.scrollIntoView({
        behavior: "smooth",
        block: "center"
    });
}


// ========================================
// 8. RESET DETECTION
// ========================================

function resetDetection() {

    selectedImage = null;

    imageInput.value = "";

    imagePreview.removeAttribute("src");
    imagePreview.hidden = true;

    document.getElementById("imageName").textContent = "";

    document.getElementById("resultCard").hidden = true;

    document.getElementById("loading").hidden = true;

    analyzeBtn.disabled = true;

    showToast("Image selection reset.");
}


// ========================================
// 9. DETECTION HISTORY
// ========================================

function saveHistory(report) {

    try {

        let history = JSON.parse(
            localStorage.getItem("faceguardHistory") || "[]"
        );

        history.unshift({
            filename: report.filename,
            result: report.response.prediction ||
                    report.response.result ||
                    "Response received",
            date: report.date,
            processingTime: report.processingTime
        });

        history = history.slice(0, 20);

        localStorage.setItem(
            "faceguardHistory",
            JSON.stringify(history)
        );

        loadHistory();

    } catch (error) {
        showToast("Unable to save browser history.");
    }
}


function loadHistory() {

    const historyList = document.getElementById("historyList");

    try {

        const history = JSON.parse(
            localStorage.getItem("faceguardHistory") || "[]"
        );

        historyList.replaceChildren();

        if (history.length === 0) {
            historyList.textContent = "No detection history available.";
            return;
        }

        history.forEach(item => {

            const row = document.createElement("div");
            row.className = "history-item";

            const name = document.createElement("span");
            name.textContent = item.filename;

            const result = document.createElement("span");
            result.textContent = item.result;

            const date = document.createElement("small");
            date.textContent = item.date;

            row.append(name, result, date);

            historyList.appendChild(row);
        });

    } catch (error) {
        historyList.textContent = "History could not be loaded.";
    }
}


function clearHistory() {

    localStorage.removeItem("faceguardHistory");

    loadHistory();

    showToast("Detection history cleared.");
}


// ========================================
// 10. DOWNLOAD / PRINT REPORT
// ========================================

function printReport() {

    if (!lastReport) {
        showToast("No detection report available.");
        return;
    }

    const report = lastReport;

    const prediction =
        report.response.prediction ||
        report.response.result ||
        "Not evaluated";

    const safe = value => String(value)
        .replace(/[&<>"']/g, character => ({
            "&": "&amp;",
            "<": "&lt;",
            ">": "&gt;",
            '"': "&quot;",
            "'": "&#39;"
        })[character]);

    const reportWindow = window.open("", "_blank");

    if (!reportWindow) {
        showToast("Please allow pop-ups to print the report.");
        return;
    }

    reportWindow.document.write(`
        <!DOCTYPE html>
        <html>
        <head>
            <title>FaceGuard AI Detection Report</title>
            <style>
                body {
                    font-family: Arial, sans-serif;
                    padding: 40px;
                    color: #10243d;
                }
                h1 { color: #1769e0; }
                .report {
                    border: 1px solid #ccc;
                    padding: 25px;
                    border-radius: 12px;
                }
                p { line-height: 2; }
            </style>
        </head>
        <body>
            <h1>FaceGuard AI</h1>
            <h2>Face Detection Report</h2>
            <div class="report">
                <p><b>File:</b> ${safe(report.filename)}</p>
                <p><b>Prediction:</b> ${safe(prediction)}</p>
                <p><b>Message:</b> ${safe(report.response.message || "No message provided")}</p>
                <p><b>Date:</b> ${safe(report.date)}</p>
                <p><b>Processing time:</b> ${safe(report.processingTime)} seconds</p>
            </div>
            <p>Generated by FaceGuard AI</p>
            <script>
                window.onload = () => window.print();
            <\/script>
        </body>
        </html>
    `);

    reportWindow.document.close();
}


// ========================================
// 11. LOGIN AND REGISTRATION INTERFACE
// ========================================

function togglePassword() {
    const password = document.getElementById("authPassword");
    const eye = document.getElementById("eyeIcon");
    const show = password.type === "password";
    password.type = show ? "text" : "password";
    eye.className = show ? "bi bi-eye-slash toggle-eye" : "bi bi-eye toggle-eye";
}
function closeAuth() {
    document.getElementById("authModal").hidden = true;
}

let registerMode = false;

function switchAuth(event) {

    event.preventDefault();

    registerMode = !registerMode;

    document.getElementById("authTitle").textContent =
        registerMode ? "Create Account" : "Welcome Back";

    document.getElementById("authSubtitle").textContent =
        registerMode ? "Join FaceGuard AI" : "Sign in to continue";

    document.getElementById("authName").hidden = !registerMode;

    document.getElementById("authName").required = registerMode;

    document.getElementById("authSubmit").textContent =
        registerMode ? "Register" : "Login";

    document.getElementById("authSwitch").innerHTML =
        registerMode
        ? 'Already have an account? <a href="#" onclick="switchAuth(event)">Login</a>'
        : 'Don\'t have an account? <a href="#" onclick="switchAuth(event)">Register</a>';
}


function togglePassword() {

    const password = document.getElementById("authPassword");

    password.type =
        password.type === "password" ? "text" : "password";
}


const AUTH_URL = "http://127.0.0.1:5000/api";

document.getElementById("authForm").addEventListener("submit", async event => {

    event.preventDefault();

    const name = document.getElementById("authName").value.trim();
    const email = document.getElementById("authEmail").value.trim();
    const password = document.getElementById("authPassword").value;

    const endpoint = registerMode ? "/register" : "/login";

    const payload = registerMode
        ? { name, email, password }
        : { email, password };

    try {

        const response = await fetch(AUTH_URL + endpoint, {
            method: "POST",
            credentials: "include",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify(payload)
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.message || "Authentication failed");
        }

        showToast(data.message);

        if (!registerMode) {
    localStorage.setItem("faceguardUser", data.user.name);

    document.getElementById("authTitle").textContent =
        "Welcome, " + data.user.name;

    document.getElementById("authSubtitle").textContent =
        "Opening the website...";

    document.getElementById("authForm").hidden = true;
    document.getElementById("authSwitch").hidden = true;

    setTimeout(() => {
        window.location.href = "analysis.html";
    }, 1200);

        } else {
            document.getElementById("authForm").reset();
            switchAuth({ preventDefault: () => {} });
        }

    } catch (error) {

        showToast(error.message || "Unable to connect to server.");

    }

});

// ========================================
// INITIALIZE WEBSITE
// ========================================

loadHistory();
function updateNavUser() {
    const name = localStorage.getItem("faceguardUser");
    const link = document.querySelector(".nav-login");
    if (!link) return;

    if (name) {
        link.textContent = "Logout (" + name + ")";
        link.onclick = e => { e.preventDefault(); logout(); };
    } else {
        link.textContent = "Login";
        link.onclick = e => { e.preventDefault(); openAuth(); };
    }
}

function logout() {
    localStorage.removeItem("faceguardUser");
    updateNavUser();
    showToast("Logged out.");
}
if(loginSuccess){
    window.location.href="about.html";
}
