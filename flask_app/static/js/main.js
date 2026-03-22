/* Skin Lesion Detector — client-side interactions */

document.addEventListener("DOMContentLoaded", function () {

    /* 1. Image preview on file select */
    var fileInput = document.querySelector('input[type=file]');
    if (fileInput) {
        fileInput.addEventListener("change", function (e) {
            var file = e.target.files[0];
            if (!file) return;
            var reader = new FileReader();
            reader.onload = function (evt) {
                var preview = document.getElementById("preview");
                if (preview) {
                    preview.src = evt.target.result;
                    preview.style.display = "block";
                }
            };
            reader.readAsDataURL(file);
        });
    }

    /* 2. Show loading overlay on form submit */
    var form = document.querySelector("form");
    if (form) {
        form.addEventListener("submit", function () {
            var overlay = document.getElementById("loading-overlay");
            if (overlay) {
                overlay.style.display = "flex";
            }
        });
    }

    /* 3. Confirm before leaving result page */
    if (window.location.pathname.includes("/result") ||
        document.getElementById("result-page")) {
        window.addEventListener("beforeunload", function (e) {
            e.preventDefault();
            e.returnValue = "";
        });
    }

});
