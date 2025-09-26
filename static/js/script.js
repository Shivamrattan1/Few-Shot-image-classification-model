// Add interactivity (e.g., form validation, animations)
document.addEventListener("DOMContentLoaded", function () {
    const trainForm = document.getElementById("train-form");
    const testForm = document.getElementById("test-form");

    // Add form validation or other interactivity here
    trainForm.addEventListener("submit", function (event) {
        const classInput = document.getElementById("class_name");
        const fileInput = document.getElementById("train_images");

        if (!classInput.value.trim()) {
            alert("Please provide a class name.");
            event.preventDefault();
        }

        if (fileInput.files.length === 0) {
            alert("Please upload at least one image.");
            event.preventDefault();
        }
    });

    testForm.addEventListener("submit", function (event) {
        const fileInput = document.getElementById("test_image");

        if (fileInput.files.length === 0) {
            alert("Please upload a valid image for testing.");
            event.preventDefault();
        }
    });
});