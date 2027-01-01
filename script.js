
const API_URL =  "https://knowledge-retrieval-system-3mm9.onrender.com";

let recognition = null;
let isListening = false;
let conversationId = null;
let currentSpeech = null;
let activeVoiceInput = null;
let pendingClarification = false;
let conversationStarted = false;

const fileInput = document.getElementById("fileInput");
const uploadButton = document.getElementById("uploadButton");
const uploadStatus = document.getElementById("uploadStatus");

const queryInput = document.getElementById("queryInput");
const searchButton = document.getElementById("searchButton");

const conversationSection =
    document.getElementById("conversationSection");
const searchResults = document.getElementById("searchResults");

const followupSection =
    document.getElementById("followupSection");
const followupInput =
    document.getElementById("followupInput");
const followupButton =
    document.getElementById("followupButton");

const voiceButton =
    document.getElementById("voiceInputButton");
const stopVoiceButton =
    document.getElementById("stopVoiceInputButton");
const voiceStatus =
    document.getElementById("voiceStatus");

const followupVoiceButton =
    document.getElementById("followupVoiceButton");
const stopFollowupVoiceButton =
    document.getElementById("stopFollowupVoiceButton");
const followupVoiceStatus =
    document.getElementById("followupVoiceStatus");

const refreshAnalyticsButton =
    document.getElementById("refreshAnalyticsButton");


/* GENERAL HELPERS */

function escapeHTML(value) {
    return String(value ?? "").replace(/[&<>"']/g, character => ({
        "&": "&amp;",
        "<": "&lt;",
        ">": "&gt;",
        '"': "&quot;",
        "'": "&#039;"
    })[character]);
}

function formatValue(value) {
    if (value === null || value === undefined || value === "") {
        return "Not available";
    }

    if (typeof value === "object") {
        return escapeHTML(JSON.stringify(value));
    }

    return escapeHTML(value);
}

function formatAnswer(text) {
    if (!text) return "No answer available.";

    let formatted = escapeHTML(text);

    formatted = formatted.replace(
        /```([\s\S]*?)```/g,
        "<pre><code>$1</code></pre>"
    );

    formatted = formatted.replace(
        /\*\*(.*?)\*\*/g,
        "<strong>$1</strong>"
    );

    formatted = formatted.replace(
        /\*(.*?)\*/g,
        "<em>$1</em>"
    );

    formatted = formatted.replace(
        /`(.*?)`/g,
        "<code>$1</code>"
    );

    return formatted.replace(/\n/g, "<br>");
}

function cleanTextForSpeech(text) {
    return String(text || "")
        .replace(/```[\s\S]*?```/g, " ")
        .replace(/`([^`]+)`/g, "$1")
        .replace(/\*\*(.*?)\*\*/g, "$1")
        .replace(/\*(.*?)\*/g, "$1")
        .replace(/__(.*?)__/g, "$1")
        .replace(/_(.*?)_/g, "$1")
        .replace(/^#{1,6}\s*/gm, "")
        .replace(/^\s*[-*+]\s+/gm, "")
        .replace(/^\s*\d+\.\s+/gm, "")
        .replace(/\[([^\]]+)\]\([^)]+\)/g, "$1")
        .replace(/[#*_~]/g, "")
        .replace(/\s+/g, " ")
        .trim();
}

async function fetchAPI(endpoint, options = {}) {
    const response = await fetch(`${API_URL}${endpoint}`, options);

    let data;

    try {
        data = await response.json();
    } catch {
        throw new Error("The server returned an invalid response.");
    }

    if (!response.ok) {
        throw new Error(
            data.detail || data.message || "Something went wrong."
        );
    }

    return data;
}

function createConversationTurn(question) {
    const turn = document.createElement("div");
    turn.className = "conversation-turn";

    turn.innerHTML = `
        <div class="user-message">
            <h4>Your Question</h4>
            <p>${escapeHTML(question)}</p>
        </div>

        <div class="assistant-message">
            <p>Processing your question...</p>
        </div>
    `;

    searchResults.appendChild(turn);
    conversationSection.hidden = false;

    turn.scrollIntoView({
        behavior: "smooth",
        block: "start"
    });

    return turn;
}

function updateTurnContent(turn, html) {
    const assistantArea =
        turn.querySelector(".assistant-message");

    if (assistantArea) {
        assistantArea.innerHTML = html;
    }
}


/* DOCUMENT UPLOAD */

if (fileInput) {
    fileInput.addEventListener("change", function () {
        if (!uploadStatus) return;

        uploadStatus.innerHTML = "";

        if (fileInput.files.length > 0) {
            uploadStatus.textContent =
                `${fileInput.files.length} file(s) selected: ` +
                Array.from(fileInput.files)
                    .map(file => file.name)
                    .join(", ");
        } else {
            uploadStatus.textContent = "No file selected.";
        }
    });
}

if (uploadButton) {
    uploadButton.addEventListener("click", async function () {
        if (!fileInput || !fileInput.files.length) {
            uploadStatus.textContent = "Please select a file first.";
            return;
        }

        const formData = new FormData();

        Array.from(fileInput.files).forEach(file => {
            formData.append("files", file);
        });

        uploadButton.disabled = true;
        uploadStatus.textContent =
            "Uploading and processing your documents...";

        try {
            const data = await fetchAPI("/upload", {
                method: "POST",
                body: formData
            });

            let html = `
                <h3>Upload Results</h3>
                <p>${escapeHTML(data.message || "Processing completed.")}</p>
            `;

            if (Array.isArray(data.files)) {
                data.files.forEach(file => {
                    html += `
                        <div class="upload-result">
                            <h4>${escapeHTML(file.original_filename || "Document")}</h4>
                            <p><strong>Status:</strong>
                                ${escapeHTML(file.status || "Unknown")}</p>
                    `;

                    if (file.status === "success") {
                        html += `
                            <p><strong>Total Characters:</strong>
                                ${formatValue(file.total_characters)}</p>
                            <p><strong>Total Chunks:</strong>
                                ${formatValue(file.total_chunks)}</p>
                            <p><strong>Indexed Chunks:</strong>
                                ${formatValue(file.indexed_chunks)}</p>
                            <p><strong>Chunk Size:</strong>
                                ${formatValue(file.chunk_size)}</p>
                            <p><strong>Chunk Overlap:</strong>
                                ${formatValue(file.chunk_overlap)}</p>
                        `;
                    } else if (file.status === "duplicate") {
                        html += `
                            <p>This document has already been indexed.</p>
                            <p>${escapeHTML(file.message || "")}</p>
                        `;
                    } else {
                        html += `
                            <p><strong>Error:</strong>
                                ${escapeHTML(file.error || "Processing failed.")}</p>
                        `;
                    }

                    html += "</div>";
                });
            } else {
                html += "<p>No individual file results were returned.</p>";
            }

            uploadStatus.innerHTML = html;
            loadAnalytics();

        } catch (error) {
            uploadStatus.innerHTML =
                `<p class="error">${escapeHTML(error.message)}</p>`;
        } finally {
            uploadButton.disabled = false;
        }
    });
}


/* VOICE INPUT */

const SpeechRecognition =
    window.SpeechRecognition ||
    window.webkitSpeechRecognition;

if (SpeechRecognition) {
    recognition = new SpeechRecognition();

    recognition.lang = "en-IN";
    recognition.continuous = false;
    recognition.interimResults = true;
    recognition.maxAlternatives = 1;

    recognition.onstart = function () {
        isListening = true;

        if (activeVoiceInput === queryInput && voiceStatus) {
            voiceStatus.textContent = "Listening... Speak your question.";
        }

        if (activeVoiceInput === followupInput && followupVoiceStatus) {
            followupVoiceStatus.textContent =
                "Listening... Speak your follow-up question.";
        }

        if (voiceButton) voiceButton.disabled = true;
        if (followupVoiceButton) followupVoiceButton.disabled = true;

        if (stopVoiceButton) stopVoiceButton.disabled = false;
        if (stopFollowupVoiceButton) {
            stopFollowupVoiceButton.disabled = false;
        }
    };

    recognition.onresult = function (event) {
        let transcript = "";

        for (let i = 0; i < event.results.length; i++) {
            transcript += event.results[i][0].transcript;
        }

        transcript = transcript.trim();

        if (activeVoiceInput && transcript) {
            activeVoiceInput.value = transcript;
        }

        if (activeVoiceInput === queryInput && voiceStatus) {
            voiceStatus.textContent = "Recognized: " + transcript;
        }

        if (activeVoiceInput === followupInput && followupVoiceStatus) {
            followupVoiceStatus.textContent =
                "Recognized: " + transcript;
        }
    };

    recognition.onerror = function (event) {
        const messages = {
            "not-allowed": "Microphone permission denied. Allow microphone access in your browser.",
            "service-not-allowed": "Speech recognition service is unavailable.",
            "no-speech": "No speech detected. Please try again.",
            "audio-capture": "No microphone detected. Check your microphone.",
            "network": "Network error during speech recognition.",
            "aborted": "Voice recognition was stopped."
        };

        const message =
            messages[event.error] || "Voice error: " + event.error;

        if (activeVoiceInput === queryInput && voiceStatus) {
            voiceStatus.textContent = message;
        }

        if (activeVoiceInput === followupInput && followupVoiceStatus) {
            followupVoiceStatus.textContent = message;
        }
    };

    recognition.onend = function () {
        isListening = false;

        if (voiceButton) voiceButton.disabled = false;
        if (followupVoiceButton) followupVoiceButton.disabled = false;

        if (stopVoiceButton) stopVoiceButton.disabled = true;
        if (stopFollowupVoiceButton) {
            stopFollowupVoiceButton.disabled = true;
        }

        activeVoiceInput = null;
    };

} else {
    if (voiceStatus) {
        voiceStatus.textContent =
            "Voice recognition is not supported. Please use Google Chrome or Microsoft Edge.";
    }

    if (followupVoiceStatus) {
        followupVoiceStatus.textContent =
            "Voice recognition is not supported in this browser.";
    }

    if (voiceButton) voiceButton.disabled = true;
    if (followupVoiceButton) followupVoiceButton.disabled = true;
}

function startVoiceRecognition(input, statusElement) {
    if (!recognition) return;

    if (isListening) {
        recognition.stop();
    }

    activeVoiceInput = input;

    try {
        recognition.start();
    } catch (error) {
        if (statusElement) {
            statusElement.textContent =
                "Microphone is already active. Please try again.";
        }
    }
}

if (voiceButton) {
    voiceButton.addEventListener("click", function () {
        startVoiceRecognition(queryInput, voiceStatus);
    });
}

if (followupVoiceButton) {
    followupVoiceButton.addEventListener("click", function () {
        startVoiceRecognition(followupInput, followupVoiceStatus);
    });
}

if (stopVoiceButton) {
    stopVoiceButton.disabled = true;

    stopVoiceButton.addEventListener("click", function () {
        if (recognition && isListening) recognition.stop();
    });
}

if (stopFollowupVoiceButton) {
    stopFollowupVoiceButton.disabled = true;

    stopFollowupVoiceButton.addEventListener("click", function () {
        if (recognition && isListening) recognition.stop();
    });
}


/* TEXT TO SPEECH */

function stopSpeaking() {
    if ("speechSynthesis" in window) {
        window.speechSynthesis.cancel();
    }

    currentSpeech = null;
}

function speakAnswer(text, statusElement, speakButton) {
    if (!("speechSynthesis" in window)) {
        if (statusElement) {
            statusElement.textContent =
                "Text-to-speech is not supported in this browser.";
        }
        return;
    }

    const cleanText = cleanTextForSpeech(text);

    if (!cleanText) {
        if (statusElement) {
            statusElement.textContent = "No answer available to read.";
        }
        return;
    }

    stopSpeaking();

    currentSpeech = new SpeechSynthesisUtterance(cleanText);
    currentSpeech.lang = "en-IN";
    currentSpeech.rate = 0.9;
    currentSpeech.pitch = 1;

    if (speakButton) speakButton.disabled = true;

    if (statusElement) {
        statusElement.textContent = "Reading answer aloud...";
    }

    const utterance = currentSpeech;

    function setVoice() {
        if (currentSpeech !== utterance) return;

        const voices = window.speechSynthesis.getVoices();

        const selectedVoice =
            voices.find(voice =>
                voice.lang.toLowerCase() === "en-in"
            ) ||
            voices.find(voice =>
                voice.lang.toLowerCase().startsWith("en-")
            );

        if (selectedVoice) {
            utterance.voice = selectedVoice;
        }

        window.speechSynthesis.speak(utterance);
    }

    utterance.onend = function () {
        if (statusElement) {
            statusElement.textContent = "Finished reading the answer.";
        }

        if (speakButton) speakButton.disabled = false;

        if (currentSpeech === utterance) {
            currentSpeech = null;
        }
    };

    utterance.onerror = function () {
        if (statusElement) {
            statusElement.textContent =
                "Unable to read the answer aloud.";
        }

        if (speakButton) speakButton.disabled = false;

        if (currentSpeech === utterance) {
            currentSpeech = null;
        }
    };

    if (window.speechSynthesis.getVoices().length > 0) {
        setVoice();
    } else {
        window.speechSynthesis.addEventListener(
            "voiceschanged",
            function loadVoices() {
                window.speechSynthesis.removeEventListener(
                    "voiceschanged",
                    loadVoices
                );

                setVoice();
            },
            { once: true }
        );

        setTimeout(setVoice, 1000);
    }
}


/* INITIAL QUESTION AND FOLLOW-UP HANDLING */

if (searchButton) {
    searchButton.addEventListener("click", submitInitialQuery);
}

if (queryInput) {
    queryInput.addEventListener("keydown", function (event) {
        if (event.key === "Enter") {
            event.preventDefault();
            submitInitialQuery();
        }
    });
}

if (followupButton) {
    followupButton.addEventListener("click", submitFollowup);
}

if (followupInput) {
    followupInput.addEventListener("keydown", function (event) {
        if (event.key === "Enter") {
            event.preventDefault();
            submitFollowup();
        }
    });
}

async function submitInitialQuery() {
    const question = queryInput.value.trim();

    if (!question) {
        alert("Please enter a question.");
        return;
    }

    if (conversationStarted) return;

    stopSpeaking();

    searchButton.disabled = true;
    queryInput.disabled = true;

    const turn = createConversationTurn(question);

    try {
        const data = await fetchAPI("/query", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({
                question: question
            })
        });

        if (data.conversation_id) {
            conversationId = data.conversation_id;
        }

        if (!conversationId) {
            throw new Error(
                "The server did not return a conversation ID."
            );
        }

        conversationStarted = true;

        displayQueryResponse(data, turn);

        if (data.status === "clarification_required") {
            pendingClarification = true;
            followupSection.hidden = true;
        } else {
            enableFollowup();
        }

        loadAnalytics();

    } catch (error) {
        updateTurnContent(
            turn,
            `<p class="error">${escapeHTML(error.message)}</p>`
        );

        queryInput.disabled = false;
        searchButton.disabled = false;

        if (!conversationStarted) {
            conversationSection.hidden = true;
        }
    }
}

async function submitFollowup() {
    const question = followupInput.value.trim();

    if (!question) {
        alert("Please enter a follow-up question.");
        return;
    }

    if (!conversationId) {
        alert("Start a conversation first.");
        return;
    }

    if (pendingClarification) {
        alert("Please complete the pending clarification first.");
        return;
    }

    stopSpeaking();

    followupButton.disabled = true;
    followupInput.disabled = true;

    const turn = createConversationTurn(question);

    try {
        const data = await fetchAPI("/query", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({
                question: question,
                conversation_id: conversationId
            })
        });

        if (data.conversation_id) {
            conversationId = data.conversation_id;
        }

        displayQueryResponse(data, turn);

        if (data.status === "clarification_required") {
            pendingClarification = true;
            followupSection.hidden = true;
        } else {
            enableFollowup();
        }

        followupInput.value = "";
        loadAnalytics();

    } catch (error) {
        updateTurnContent(
            turn,
            `<p class="error">${escapeHTML(error.message)}</p>`
        );

        followupInput.disabled = false;
        followupButton.disabled = false;
    }
}

function enableFollowup() {
    pendingClarification = false;
    followupSection.hidden = false;
    followupInput.disabled = false;
    followupButton.disabled = false;

    followupInput.focus();
}


/* DISPLAY RESPONSE */

function displayQueryResponse(data, turn) {
    if (!turn) return;

    if (data.status === "clarification_required") {
        displayClarification(data, turn);
        return;
    }

    const result = data.result || data;
    const answer = result.answer || data.answer || "";

    const isInsufficient = [
        "insufficient_evidence",
        "no_results",
        "no_relevant_results"
    ].includes(result.status) ||
    [
        "insufficient_evidence",
        "no_results",
        "no_relevant_results"
    ].includes(data.status);

    let html = "";

    if (isInsufficient) {
        html += `
            <div class="answer-section">
                <h3>Insufficient Evidence</h3>
                <p>${formatAnswer(
                    answer ||
                    "The available documents do not contain sufficient information to answer this question reliably."
                )}</p>
            </div>
        `;
    } else {
        html += `
            <div class="answer-section">
                <h3>Answer</h3>
                <div>${formatAnswer(answer)}</div>
            </div>
        `;
    }

    const classification =
        data.query_classification ||
        result.query_classification;

    if (classification) {
        html += `
            <div class="classification-section">
                <h4>Query Classification</h4>
                <p>${formatValue(classification)}</p>
            </div>
        `;
    }

    html += displayConfidence(result);

    if (answer) {
        html += `
            <div class="speech-controls">
                <button type="button" class="speak-answer-button">
                    Speak Answer
                </button>

                <button type="button" class="stop-speaking-button">
                    Stop Speaking
                </button>

                <p class="speech-output-status"></p>
            </div>
        `;
    }

    html += displaySources(
        result.sources || data.sources || []
    );

    html += displayRetrievalSummary(
        result.retrieval_summary ||
        data.retrieval_summary ||
        result
    );

    updateTurnContent(turn, html);

    const speakButton =
        turn.querySelector(".speak-answer-button");

    const stopButton =
        turn.querySelector(".stop-speaking-button");

    const speechStatus =
        turn.querySelector(".speech-output-status");

    if (speakButton) {
        speakButton.addEventListener("click", function () {
            speakAnswer(answer, speechStatus, speakButton);
        });
    }

    if (stopButton) {
        stopButton.addEventListener("click", function () {
            stopSpeaking();

            if (speechStatus) {
                speechStatus.textContent = "Speech stopped.";
            }

            if (speakButton) speakButton.disabled = false;
        });
    }
}


/* CONFIDENCE DISPLAY */

function displayConfidence(data) {
    const confidence =
        data.confidence_score ??
        data.confidence ??
        null;

    const label =
        data.confidence_label || "Not available";

    if (confidence === null && label === "Not available") {
        return "";
    }

    let percentage = confidence;

    if (typeof percentage === "number" && percentage <= 1) {
        percentage *= 100;
    }

    return `
        <div class="confidence-section">
            <h4>Response Confidence</h4>

            <p><strong>Confidence Level:</strong>
                ${formatValue(label)}</p>

            <p><strong>Confidence Score:</strong>
                ${percentage === null
                    ? "Not available"
                    : escapeHTML(Number(percentage).toFixed(2) + "%")}
            </p>
        </div>
    `;
}


/* SOURCE TRANSPARENCY */

function displaySources(sources) {
    if (!Array.isArray(sources) || sources.length === 0) {
        return `
            <div class="sources-section">
                <h4>Retrieved Sources</h4>
                <p>No source information available.</p>
            </div>
        `;
    }

    let html = `
        <div class="sources-section">
            <h3>Retrieved Sources</h3>
    `;

    sources.forEach((source, index) => {
        const filename =
            source.original_filename ||
            source.filename ||
            source.source ||
            "Source document";

        const content =
            source.content ||
            source.text ||
            source.chunk ||
            source.chunk_text ||
            "";

        const score =
            source.relevance_score ??
            source.score ??
            source.similarity ??
            null;

        html += `
            <div class="source-item">
                <h4>Source ${index + 1}: ${escapeHTML(filename)}</h4>

                <p><strong>Relevance Score:</strong>
                    ${formatValue(score)}</p>

                <p><strong>Content:</strong></p>
                <p>${formatAnswer(content)}</p>

                <p><strong>Chunk ID:</strong>
                    ${formatValue(source.chunk_id || source.id)}
                </p>
            </div>
        `;
    });

    html += "</div>";

    return html;
}


/* RETRIEVAL SUMMARY */

function displayRetrievalSummary(data) {
    if (!data || typeof data !== "object") return "";

    const totalRetrieved =
        data.total_retrieved ??
        data.retrieved_count;

    const totalRelevant =
        data.total_relevant ??
        data.relevant_count;

    if (
        totalRetrieved === undefined &&
        totalRelevant === undefined
    ) {
        return "";
    }

    return `
        <div class="retrieval-summary">
            <h3>Retrieval Summary</h3>

            <p><strong>Total Retrieved Chunks:</strong>
                ${formatValue(totalRetrieved)}</p>

            <p><strong>Relevant Chunks:</strong>
                ${formatValue(totalRelevant)}</p>
        </div>
    `;
}


/* CLARIFICATION AGENT */

function displayClarification(data, turn) {
    const clarificationId =
        data.clarification_id ||
        (data.clarification &&
            data.clarification.clarification_id);

    const question =
        data.clarification_question ||
        data.clarification ||
        data.question ||
        "Please provide additional information to clarify your question.";

    const clarificationText =
        typeof question === "object"
            ? question.question || question.message
            : question;

    const html = `
        <div class="clarification-section">
            <h3>Clarification Required</h3>

            <p>${formatValue(clarificationText)}</p>

            <input
                type="text"
                class="clarification-response"
                placeholder="Enter your clarification"
            >

            <button
                type="button"
                class="submit-clarification-button"
                ${clarificationId ? "" : "disabled"}
            >
                Submit Clarification
            </button>

            <p class="clarification-status"></p>
        </div>
    `;

    updateTurnContent(turn, html);

    const submitButton =
        turn.querySelector(".submit-clarification-button");

    if (submitButton && clarificationId) {
        submitButton.addEventListener("click", function () {
            submitClarification(clarificationId, turn);
        });

        const input =
            turn.querySelector(".clarification-response");

        input.addEventListener("keydown", function (event) {
            if (event.key === "Enter") {
                event.preventDefault();
                submitClarification(clarificationId, turn);
            }
        });
    }
}

async function submitClarification(clarificationId, turn) {
    const input =
        turn.querySelector(".clarification-response");

    const status =
        turn.querySelector(".clarification-status");

    const submitButton =
        turn.querySelector(".submit-clarification-button");

    const clarificationResponse =
        input ? input.value.trim() : "";

    if (!clarificationResponse) {
        if (status) {
            status.textContent =
                "Please enter your clarification.";
        }
        return;
    }

    if (submitButton) submitButton.disabled = true;
    if (input) input.disabled = true;

    if (status) {
        status.textContent =
            "Processing your clarification...";
    }

    try {
        const data = await fetchAPI("/clarify", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({
                clarification_id: clarificationId,
                clarification_response: clarificationResponse
            })
        });

        if (data.conversation_id) {
            conversationId = data.conversation_id;
        }

        if (data.status === "clarification_required") {
            displayClarification(data, turn);
            pendingClarification = true;
        } else {
            displayQueryResponse(data, turn);
            enableFollowup();
        }

        loadAnalytics();

    } catch (error) {
        if (status) {
            status.textContent = error.message;
        }

        if (submitButton) submitButton.disabled = false;
        if (input) input.disabled = false;
    }
}


/* ANALYTICS DASHBOARD */

function updateDashboardElement(id, value) {
    const element = document.getElementById(id);

    if (element) {
        element.textContent = value;
    }
}

function displayAnalytics(data) {
    if (!data) return;

    updateDashboardElement(
        "totalQueries",
        data.total_queries ?? 0
    );

    updateDashboardElement(
        "answeredQueries",
        data.answered_queries ?? 0
    );

    updateDashboardElement(
        "unansweredQueries",
        data.unanswered_queries ?? 0
    );

    updateDashboardElement(
        "lowConfidenceQueries",
        data.low_confidence_queries ?? 0
    );

    const answerRate = data.answer_rate;

    updateDashboardElement(
        "answerRate",
        answerRate === undefined || answerRate === null
            ? "0%"
            : `${Number(answerRate).toFixed(2)}%`
    );

    displayCommonTopics(data.common_topics || []);
    displayQueryDistribution(
        data.query_type_distribution || {}
    );
    displayKnowledgeGaps(data.knowledge_gaps || []);
    displayRecentQueries(data.recent_queries || []);

    const status = document.getElementById("analyticsStatus");

    if (status) {
        status.textContent = "Analytics updated successfully.";
    }
}

function displayCommonTopics(topics) {
    const element = document.getElementById("commonTopics");

    if (!element) return;

    if (!Array.isArray(topics) || topics.length === 0) {
        element.innerHTML = "<p>No common topics available yet.</p>";
        return;
    }

    element.innerHTML = topics.map(topic => {
        if (typeof topic === "object") {
            return `
                <div class="analytics-item">
                    <strong>${formatValue(topic.topic || topic.name)}</strong>
                    <span>Count: ${formatValue(topic.count)}</span>
                </div>
            `;
        }

        return `<div class="analytics-item">${formatValue(topic)}</div>`;
    }).join("");
}

function displayQueryDistribution(distribution) {
    const element = document.getElementById("queryDistribution");

    if (!element) return;

    if (
        !distribution ||
        typeof distribution !== "object" ||
        Object.keys(distribution).length === 0
    ) {
        element.innerHTML =
            "<p>No query distribution data available.</p>";
        return;
    }

    element.innerHTML = Object.entries(distribution).map(
        ([type, count]) => `
            <div class="analytics-item">
                <strong>${escapeHTML(type)}</strong>
                <span>${formatValue(count)}</span>
            </div>
        `
    ).join("");
}

function displayKnowledgeGaps(gaps) {
    const element = document.getElementById("knowledgeGaps");

    if (!element) return;

    if (!Array.isArray(gaps) || gaps.length === 0) {
        element.innerHTML =
            "<p>No knowledge gaps detected yet.</p>";
        return;
    }

    element.innerHTML = gaps.map(gap => {
        if (typeof gap === "object") {
            return `
                <div class="analytics-item">
                    <p><strong>Query:</strong>
                        ${formatValue(
                            gap.question || gap.query || gap.topic
                        )}</p>

                    <p><strong>Count:</strong>
                        ${formatValue(gap.count)}</p>
                </div>
            `;
        }

        return `
            <div class="analytics-item">
                ${formatValue(gap)}
            </div>
        `;
    }).join("");
}

function displayRecentQueries(queries) {
    const element = document.getElementById("recentQueries");

    if (!element) return;

    if (!Array.isArray(queries) || queries.length === 0) {
        element.innerHTML =
            "<p>No recent queries available.</p>";
        return;
    }

    element.innerHTML = queries.map(query => `
        <div class="analytics-item">
            <p><strong>Question:</strong>
                ${formatValue(query.question)}</p>

            <p><strong>Status:</strong>
                ${formatValue(query.status)}</p>

            <p><strong>Query Type:</strong>
                ${formatValue(query.query_type)}</p>

            <p><strong>Confidence:</strong>
                ${formatValue(query.confidence_label)}</p>

            <p><strong>Timestamp:</strong>
                ${formatValue(query.timestamp)}</p>
        </div>
    `).join("");
}

async function loadAnalytics() {
    try {
        const data = await fetchAPI("/analytics");
        displayAnalytics(data);

    } catch (error) {
        console.error("Analytics loading error:", error);

        const status =
            document.getElementById("analyticsStatus");

        if (status) {
            status.textContent =
                "Unable to load analytics. Please try refreshing.";
        }

        const gaps =
            document.getElementById("knowledgeGaps");

        if (gaps) {
            gaps.textContent =
                "Unable to load analytics. Please try refreshing.";
        }
    }
}

if (refreshAnalyticsButton) {
    refreshAnalyticsButton.addEventListener(
        "click",
        loadAnalytics
    );
}


/* INITIAL ANALYTICS LOAD */

loadAnalytics();
