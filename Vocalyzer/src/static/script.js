const recordButton = document.getElementById('recordButton');
const statusDiv = document.getElementById('status');
const resultDiv = document.getElementById('result');

let isRecording = false;
let mediaRecorder;
let chunks = [];

recordButton.addEventListener('click', () => {
    if (!isRecording) {
        startRecording();
    } else {
        stopRecording();
    }
});

function startRecording() {
    navigator.mediaDevices.getUserMedia({ audio: true })
        .then(stream => {
            mediaRecorder = new MediaRecorder(stream);
            mediaRecorder.start();
            isRecording = true;

            recordButton.textContent = 'Stop Recording';
            recordButton.classList.add('recording');
            statusDiv.textContent = 'Recording...';
            resultDiv.textContent = '';
            
            mediaRecorder.addEventListener("dataavailable", event => {
                chunks.push(event.data);
            });
        })
        .catch(error => {
            statusDiv.textContent = 'Error: Could not access microphone.';
            console.error('Error accessing microphone', error);
        });
}

function stopRecording() {
    mediaRecorder.stop();
    isRecording = false;
    recordButton.textContent = 'Start Recording';
    recordButton.classList.remove('recording');
    statusDiv.textContent = 'Processing...';

    mediaRecorder.addEventListener("stop", () => {
        const audioBlob = new Blob(chunks, { type: 'audio/wav' });
        chunks = [];
        sendAudioToServer(audioBlob);
    });
}

function sendAudioToServer(audioBlob) {
    const formData = new FormData();
    formData.append('file', audioBlob, 'recording.wav');

    fetch('http://127.0.0.1:8000/predict', {
        method: 'POST',
        body: formData
    })
    .then(response => response.json())
    .then(data => {
        statusDiv.textContent = 'Click to record again.';
        if (data.emotion) {
            resultDiv.textContent = `Predicted Emotion: ${data.emotion.charAt(0).toUpperCase() + data.emotion.slice(1)}`;
        } else {
            resultDiv.textContent = 'Could not determine emotion.';
        }
    })
    .catch(error => {
        statusDiv.textContent = 'Error processing audio.';
        console.error('Error:', error);
    });
}