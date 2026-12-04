
import { useState } from "react";
import "./App.css";

function App() {
  const [text, setText] = useState("");
  const [result, setResult] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const analyzeSentiment = async () => {
    if (!text.trim()) {
      setError("Please enter text or emojis first.");
      setResult("");
      return;
    }

    setLoading(true);
    setError("");
    setResult("");

    try {
      const response = await fetch("http://127.0.0.1:5000/predict", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ text: text }),
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.error || "Something went wrong.");
      }

      setResult(data.sentiment);
    } catch (err) {
      setError(
        err.message === "Failed to fetch"
          ? "Unable to connect. Please check whether Flask is running."
          : err.message
      );
    } finally {
      setLoading(false);
    }
  };

  const clearText = () => {
    setText("");
    setResult("");
    setError("");
  };

  const addEmoji = (emoji) => {
    setText((previous) => previous + emoji);
    setResult("");
    setError("");
  };

  return (
    <div className="app">
      <div className="container">
        <div className="icon">💬</div>

        <h1>Sentiment Analysis</h1>

        <p className="subtitle">
          Discover the emotion behind your words and emojis using Machine Learning.
        </p>

        <div className="input-section">
          <label>Enter your text or emojis</label>

          <textarea
            placeholder="Type a sentence or enter emojis like ❤️ 😍 😭..."
            value={text}
            onChange={(e) => {
              setText(e.target.value);
              setError("");
              setResult("");
            }}
          />

          <p className="emoji-heading">Try these emojis:</p>

          <div className="emoji-buttons">
            {["❤️", "😍", "😊", "😂", "😭", "💔", "😡", "👍", "😐"].map(
              (emoji) => (
                <button
                  type="button"
                  className="emoji-btn"
                  key={emoji}
                  onClick={() => addEmoji(emoji)}
                >
                  {emoji}
                </button>
              )
            )}
          </div>

          <div className="buttons">
            <button
              className="analyze-btn"
              onClick={analyzeSentiment}
              disabled={loading}
            >
              {loading ? "Analyzing..." : "Analyze Sentiment"}
            </button>

            <button className="clear-btn" onClick={clearText}>
              Clear
            </button>
          </div>
        </div>

        {error && <p className="error">{error}</p>}

        {result && (
          <div className={`result ${result.toLowerCase()}`}>
            <h2>Prediction Result</h2>
            <p>{result}</p>
          </div>
        )}

        <div className="info">
          <span>😊 Positive</span>
          <span>😐 Neutral</span>
          <span>😞 Negative</span>
        </div>

        <footer>
          Powered by React, Flask & Machine Learning
        </footer>
      </div>
    </div>
  );
}

export default App;
