/**
 * Face Detection & Recognition - Frontend Application
 * Handles video streaming, face registration, and database management
 */

// State
const state = {
    isStreaming: false,
    registerImage: null,
    currentTab: 'detect'
};

// DOM Elements
const elements = {
    videoFeed: document.getElementById('video-feed'),
    videoOverlay: document.getElementById('video-overlay'),
    startBtn: document.getElementById('start-btn'),
    stopBtn: document.getElementById('stop-btn'),
    captureBtn: document.getElementById('capture-btn'),
    uploadArea: document.getElementById('upload-area'),
    uploadInput: document.getElementById('upload-input'),
    uploadResult: document.getElementById('upload-result'),
    resultImage: document.getElementById('result-image'),
    resultInfo: document.getElementById('result-info'),
    navBtns: document.querySelectorAll('.nav-btn'),
    tabContents: document.querySelectorAll('.tab-content'),
    personName: document.getElementById('person-name'),
    captureRegisterBtn: document.getElementById('capture-register-btn'),
    registerUpload: document.getElementById('register-upload'),
    saveFaceBtn: document.getElementById('save-face-btn'),
    registerPreview: document.getElementById('register-preview'),
    registerOverlay: document.getElementById('register-overlay'),
    totalPeople: document.getElementById('total-people'),
    totalFaces: document.getElementById('total-faces'),
    peopleList: document.getElementById('people-list'),
    emptyState: document.getElementById('empty-state'),
    clearDbBtn: document.getElementById('clear-db-btn'),
    toast: document.getElementById('toast')
};

// Initialize
document.addEventListener('DOMContentLoaded', () => {
    initNavigation();
    initVideoControls();
    initUpload();
    initRegistration();
    initDatabase();
    loadDatabaseStats();
});

// Navigation
function initNavigation() {
    elements.navBtns.forEach(btn => {
        btn.addEventListener('click', () => {
            const tab = btn.dataset.tab;
            switchTab(tab);
        });
    });
}

function switchTab(tab) {
    state.currentTab = tab;
    elements.navBtns.forEach(btn => btn.classList.toggle('active', btn.dataset.tab === tab));
    elements.tabContents.forEach(content => content.classList.toggle('active', content.id === `${tab}-tab`));
    if (tab === 'database') loadDatabaseStats();
}

// Video Controls
function initVideoControls() {
    elements.startBtn.addEventListener('click', startStream);
    elements.stopBtn.addEventListener('click', stopStream);
    elements.captureBtn.addEventListener('click', captureFrame);
}

function startStream() {
    state.isStreaming = true;
    elements.videoFeed.src = '/video_feed';
    elements.videoOverlay.classList.add('hidden');
    elements.startBtn.disabled = true;
    elements.stopBtn.disabled = false;
    elements.captureBtn.disabled = false;
}

function stopStream() {
    state.isStreaming = false;
    fetch('/stop_stream', { method: 'POST' });
    elements.videoFeed.src = '';
    elements.videoOverlay.classList.remove('hidden');
    elements.startBtn.disabled = false;
    elements.stopBtn.disabled = true;
    elements.captureBtn.disabled = true;
}

async function captureFrame() {
    try {
        const response = await fetch('/capture', { method: 'POST' });
        const data = await response.json();
        if (data.image) {
            elements.uploadResult.hidden = false;
            elements.resultImage.src = data.image;
            displayFaceResults(data.faces);
        }
    } catch (error) {
        showToast('Failed to capture frame', 'error');
    }
}

// Upload
function initUpload() {
    elements.uploadArea.addEventListener('click', () => elements.uploadInput.click());
    elements.uploadInput.addEventListener('change', handleUpload);

    elements.uploadArea.addEventListener('dragover', e => {
        e.preventDefault();
        elements.uploadArea.classList.add('dragover');
    });
    elements.uploadArea.addEventListener('dragleave', () => elements.uploadArea.classList.remove('dragover'));
    elements.uploadArea.addEventListener('drop', e => {
        e.preventDefault();
        elements.uploadArea.classList.remove('dragover');
        if (e.dataTransfer.files.length) {
            elements.uploadInput.files = e.dataTransfer.files;
            handleUpload();
        }
    });
}

async function handleUpload() {
    const file = elements.uploadInput.files[0];
    if (!file) return;

    const formData = new FormData();
    formData.append('image', file);

    try {
        const response = await fetch('/detect', { method: 'POST', body: formData });
        const data = await response.json();

        if (data.image) {
            elements.uploadResult.hidden = false;
            elements.resultImage.src = data.image;
            displayFaceResults(data.faces);
        }
    } catch (error) {
        showToast('Failed to detect faces', 'error');
    }
}

function displayFaceResults(faces) {
    if (!faces || !faces.length) {
        elements.resultInfo.innerHTML = '<p>No faces detected</p>';
        return;
    }

    const html = faces.map((face, i) => `
        <div class="person-item">
            <div class="person-info">
                <div class="person-avatar">${face.name === 'Unknown' ? '?' : face.name.charAt(0).toUpperCase()}</div>
                <div>
                    <div class="person-name">${face.name}</div>
                    <div class="person-count">${face.name !== 'Unknown' ? `${Math.round(face.confidence * 100)}% confidence` : 'Not recognized'}</div>
                </div>
            </div>
        </div>
    `).join('');

    elements.resultInfo.innerHTML = `<p style="margin-bottom:1rem"><strong>${faces.length}</strong> face(s) detected</p>${html}`;
}

// Registration
function initRegistration() {
    elements.captureRegisterBtn.addEventListener('click', captureForRegistration);
    elements.registerUpload.addEventListener('change', handleRegisterUpload);
    elements.saveFaceBtn.addEventListener('click', saveFace);
    elements.personName.addEventListener('input', updateSaveButton);
}

async function captureForRegistration() {
    try {
        const response = await fetch('/capture', { method: 'POST' });
        const data = await response.json();

        if (data.image && data.faces && data.faces.length > 0) {
            state.registerImage = data.image;
            elements.registerPreview.src = data.image;
            elements.registerOverlay.classList.add('hidden');
            updateSaveButton();
            showToast('Face captured successfully', 'success');
        } else {
            showToast('No face detected in frame', 'error');
        }
    } catch (error) {
        showToast('Failed to capture face', 'error');
    }
}

function handleRegisterUpload() {
    const file = elements.registerUpload.files[0];
    if (!file) return;

    const reader = new FileReader();
    reader.onload = e => {
        state.registerImage = e.target.result;
        elements.registerPreview.src = e.target.result;
        elements.registerOverlay.classList.add('hidden');
        updateSaveButton();
    };
    reader.readAsDataURL(file);
}

function updateSaveButton() {
    const hasName = elements.personName.value.trim().length > 0;
    const hasImage = state.registerImage !== null;
    elements.saveFaceBtn.disabled = !(hasName && hasImage);
}

async function saveFace() {
    const name = elements.personName.value.trim();
    if (!name || !state.registerImage) return;

    try {
        const file = elements.registerUpload.files[0];
        const formData = new FormData();
        formData.append('name', name);

        if (file) {
            formData.append('image', file);
            const response = await fetch('/register_image', { method: 'POST', body: formData });
            const data = await response.json();

            if (data.status === 'success') {
                showToast(`${name} registered successfully!`, 'success');
                resetRegistration();
            } else {
                showToast(data.error || 'Registration failed', 'error');
            }
        } else {
            const response = await fetch('/register', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ name })
            });
            const data = await response.json();

            if (data.status === 'success') {
                showToast(`${name} registered successfully!`, 'success');
                resetRegistration();
            } else {
                showToast(data.error || 'Registration failed', 'error');
            }
        }
    } catch (error) {
        showToast('Failed to register face', 'error');
    }
}

function resetRegistration() {
    state.registerImage = null;
    elements.registerPreview.src = '';
    elements.registerOverlay.classList.remove('hidden');
    elements.personName.value = '';
    elements.saveFaceBtn.disabled = true;
}

// Database
function initDatabase() {
    elements.clearDbBtn.addEventListener('click', clearDatabase);
}

async function loadDatabaseStats() {
    try {
        const response = await fetch('/people');
        const data = await response.json();

        elements.totalPeople.textContent = data.unique_people || 0;
        elements.totalFaces.textContent = data.total_faces || 0;

        if (data.people && data.people.length > 0) {
            elements.emptyState.hidden = true;
            renderPeopleList(data.people);
        } else {
            elements.emptyState.hidden = false;
        }
    } catch (error) {
        console.error('Failed to load database stats:', error);
    }
}

function renderPeopleList(people) {
    const html = people.map(name => `
        <div class="person-item">
            <div class="person-info">
                <div class="person-avatar">${name.charAt(0).toUpperCase()}</div>
                <div class="person-name">${name}</div>
            </div>
            <button class="btn btn-danger" onclick="deletePerson('${name}')">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                    <polyline points="3 6 5 6 21 6"/>
                    <path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"/>
                </svg>
                Delete
            </button>
        </div>
    `).join('');

    elements.peopleList.innerHTML = html;
}

async function deletePerson(name) {
    if (!confirm(`Delete ${name} from database?`)) return;

    try {
        const response = await fetch(`/people/${encodeURIComponent(name)}`, { method: 'DELETE' });
        const data = await response.json();

        if (data.status === 'success') {
            showToast(`${name} deleted`, 'success');
            loadDatabaseStats();
        } else {
            showToast(data.error || 'Delete failed', 'error');
        }
    } catch (error) {
        showToast('Failed to delete person', 'error');
    }
}

async function clearDatabase() {
    if (!confirm('Are you sure you want to delete ALL registered faces? This cannot be undone.')) return;

    try {
        const response = await fetch('/clear', { method: 'POST' });
        const data = await response.json();

        if (data.status === 'success') {
            showToast('Database cleared', 'success');
            loadDatabaseStats();
        }
    } catch (error) {
        showToast('Failed to clear database', 'error');
    }
}

// Toast
function showToast(message, type = 'success') {
    elements.toast.className = `toast ${type} show`;
    elements.toast.querySelector('.toast-message').textContent = message;
    setTimeout(() => elements.toast.classList.remove('show'), 3000);
}
