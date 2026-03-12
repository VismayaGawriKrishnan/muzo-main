// common client-side behavior extracted from templates

// sidebar nav behaviour is now purely link based

function showLoading() {
    const loading = document.getElementById('loading');
    if (loading) loading.style.display = 'block';
    const uploadArea = document.getElementById('uploadArea');
    if (uploadArea) uploadArea.style.pointerEvents = 'none';
    const submit = document.querySelector('#uploadForm button[type=submit]');
    if (submit) submit.disabled = true;
}

// drag & drop support for analyse page
(function() {
    const uploadArea = document.getElementById('uploadArea');
    if (!uploadArea) return;

    const fileInput = uploadArea.querySelector('input[type=file]');
    uploadArea.addEventListener('click', () => fileInput.click());
    uploadArea.addEventListener('dragover', e => {
        e.preventDefault();
        uploadArea.style.background = 'rgba(29, 185, 84, 0.3)';
    });
    uploadArea.addEventListener('dragleave', () => {
        uploadArea.style.background = 'rgba(29, 185, 84, 0.1)';
    });
    uploadArea.addEventListener('drop', e => {
        e.preventDefault();
        uploadArea.style.background = 'rgba(29, 185, 84, 0.1)';
        if (e.dataTransfer.files.length) {
            fileInput.files = e.dataTransfer.files;
        }
    });
})();

// waveform drawing utility
function drawWaveform(arrayBuffer) {
    const canvas = document.getElementById('waveform');
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    const audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    audioCtx.decodeAudioData(arrayBuffer, buffer => {
        const data = buffer.getChannelData(0);
        const step = Math.ceil(data.length / canvas.width);
        const amp = canvas.height / 2;
        ctx.fillStyle = '#1DB954';
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        for (let i=0; i < canvas.width; i++) {
            let min = 1.0, max = -1.0;
            for (let j=0; j<step; j++) {
                const datum = data[(i*step)+j];
                if (datum < min) min = datum;
                if (datum > max) max = datum;
            }
            ctx.fillRect(i, (1+min)*amp, 1, Math.max(1, (max-min)*amp));
        }
    });
}

window.addEventListener('load', () => {
    const audioEl = document.getElementById('audioPlayer');
    if (audioEl) {
        audioEl.muted = false;
        audioEl.volume = 1.0;
        fetch(audioEl.querySelector('source').src)
            .then(r => r.arrayBuffer())
            .then(drawWaveform);
        audioEl.play().catch(() => {
            console.log('autoplay blocked');
            const notice = document.getElementById('autoplayNotice');
            if (notice) notice.style.display = 'block';
        });
    }
    const form = document.getElementById('uploadForm');
    if (form) {
        form.addEventListener('submit', showLoading);
    }
});