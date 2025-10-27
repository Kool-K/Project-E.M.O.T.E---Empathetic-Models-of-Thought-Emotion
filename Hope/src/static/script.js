document.addEventListener('DOMContentLoaded', () => {
    const chatBox = document.getElementById('chat-box');
    const chatForm = document.getElementById('chat-form');
    const userInput = document.getElementById('user-input');
    const clearBtn = document.getElementById('clear-btn');

    // Greeting on load
    addMessageToChatBox('bot', "Hi there 🌻 I’m Hope. How are you feeling today?");

    chatForm.addEventListener('submit', (e) => {
        e.preventDefault();
        const message = userInput.value.trim();
        if (message) {
            addMessageToChatBox('user', message);
            sendUserMessage(message);
            userInput.value = '';
            userInput.focus();
        }
    });

    // clear chat button
    if (clearBtn) {
        clearBtn.addEventListener('click', async () => {
            try {
                await fetch('/clear', { method: 'POST' });
                chatBox.innerHTML = '';
                addMessageToChatBox('bot', "Hi there 🌻 I’m Hope. How are you feeling today?");
            } catch (err) {
                console.error(err);
            }
        });
    }

    function createMessageElement(sender, message) {
        const messageDiv = document.createElement('div');
        messageDiv.classList.add('message', sender === 'user' ? 'user-message' : 'bot-message');

        const bubble = document.createElement('div');
        bubble.classList.add('bubble');

        const p = document.createElement('p');
        // preserve line breaks
        p.innerHTML = escapeHtml(message).replace(/\n/g, '<br>');
        bubble.appendChild(p);

        messageDiv.appendChild(bubble);
        return messageDiv;
    }

    function addMessageToChatBox(sender, message) {
        const messageDiv = createMessageElement(sender, message);
        chatBox.appendChild(messageDiv);
        chatBox.scrollTop = chatBox.scrollHeight;
    }

    function showTypingIndicator() {
        const typingDiv = document.createElement('div');
        typingDiv.classList.add('message', 'bot-message');
        typingDiv.id = 'typing-indicator';

        const bubble = document.createElement('div');
        bubble.classList.add('bubble');

        bubble.innerHTML = '<p class="typing-dots"><span class="dot"></span><span class="dot"></span><span class="dot"></span></p>';
        typingDiv.appendChild(bubble);

        chatBox.appendChild(typingDiv);
        chatBox.scrollTop = chatBox.scrollHeight;
    }

    function removeTypingIndicator() {
        const typingDiv = document.getElementById('typing-indicator');
        if (typingDiv) chatBox.removeChild(typingDiv);
    }

    function escapeHtml(text) {
        const map = {
            '&': '&amp;',
            '<': '&lt;',
            '>': '&gt;',
            '"': '&quot;',
            "'": '&#039;'
        };
        return text.replace(/[&<>"']/g, function(m) { return map[m]; });
    }

    async function sendUserMessage(message) {
        showTypingIndicator();
        try {
            const response = await fetch('/chat', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ message: message }),
            });

            const data = await response.json();

            // simulate typing delay based on message length for a more human feel
            const baseDelay = 600; // ms
            const perChar = 18; // ms per character
            const maxDelay = 3000; // cap
            const approxDelay = Math.min(baseDelay + (data.response.length * perChar), maxDelay);

            removeTypingIndicator();
            // small pause to feel natural
            setTimeout(() => {
                addMessageToChatBox('bot', data.response);
            }, approxDelay);

        } catch (error) {
            console.error('Error:', error);
            removeTypingIndicator();
            addMessageToChatBox('bot', "Sorry, I’m having trouble connecting right now. Please try again.");
        }
    }
});
