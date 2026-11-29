
document.addEventListener("DOMContentLoaded", function () {
    const fileInput = document.getElementById("resume_pdf");
    const fileName = document.getElementById("fileName");
    const uploadArea = document.getElementById("uploadArea");
    const form = document.getElementById("evaluationForm");
    const evaluateButton = document.getElementById("evaluateButton");
    const buttonText = document.getElementById("buttonText");

    // Display selected PDF filename
    if (fileInput) {
        fileInput.addEventListener("change", function () {
            const file = fileInput.files[0];

            if (!file) {
                fileName.textContent = "PDF only · Maximum 10 MB";
                return;
            }

            if (!file.name.toLowerCase().endsWith(".pdf")) {
                fileName.textContent = "Please select a PDF file.";
                fileInput.value = "";
                return;
            }

            if (file.size > 10 * 1024 * 1024) {
                fileName.textContent = "File exceeds the 10 MB limit.";
                fileInput.value = "";
                return;
            }

            fileName.textContent = "Selected: " + file.name;
        });
    }

    // Drag-and-drop support
    if (uploadArea && fileInput) {
        ["dragenter", "dragover"].forEach(function (eventName) {
            uploadArea.addEventListener(eventName, function (event) {
                event.preventDefault();
                uploadArea.classList.add("drag-over");
            });
        });

        ["dragleave", "drop"].forEach(function (eventName) {
            uploadArea.addEventListener(eventName, function (event) {
                event.preventDefault();
                uploadArea.classList.remove("drag-over");
            });
        });

        uploadArea.addEventListener("drop", function (event) {
            const files = event.dataTransfer.files;

            if (files.length > 0) {
                fileInput.files = files;
                fileInput.dispatchEvent(new Event("change"));
            }
        });
    }

    // Loading state during evaluation
    if (form) {
        form.addEventListener("submit", function () {
            if (evaluateButton) {
                evaluateButton.disabled = true;
                buttonText.textContent = "Evaluating candidate...";
            }
        });
    }
});
