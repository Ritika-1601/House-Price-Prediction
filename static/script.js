
// =====================================
// HOUSEPRED THEME MANAGEMENT
// =====================================

function applyTheme() {
    const savedTheme = localStorage.getItem("theme");
    const isDark = savedTheme === "dark";

    document.body.classList.toggle("dark-mode", isDark);

    const button = document.querySelector(".theme-toggle");

    if (button) {
        button.textContent = isDark
            ? "☀️ Light Mode"
            : "🌙 Dark Mode";
    }
}

function toggleTheme() {
    const isDark = document.body.classList.toggle("dark-mode");

    localStorage.setItem("theme", isDark ? "dark" : "light");

    applyTheme();
}

// =====================================
// DELETE CONFIRMATION
// =====================================

function confirmDelete() {
    return confirm(
        "Are you sure you want to delete this house prediction from your history?"
    );
}

// Apply saved theme when page loads
document.addEventListener("DOMContentLoaded", applyTheme);
