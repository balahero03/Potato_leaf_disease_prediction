import { useState, useRef } from 'react'
import './App.css'

function App() {
  const [selectedFile, setSelectedFile] = useState(null)
  const [preview, setPreview] = useState(null)
  const [loading, setLoading] = useState(false)
  const [result, setResult] = useState(null)
  const fileInputRef = useRef(null)

  const handleFileChange = (e) => {
    const file = e.target.files[0]
    if (file) {
      processFile(file)
    }
  }

  const processFile = (file) => {
    setSelectedFile(file)
    const reader = new FileReader()
    reader.onloadend = () => {
      setPreview(reader.result)
    }
    reader.readAsDataURL(file)
    setResult(null)
  }

  const handleDrop = (e) => {
    e.preventDefault()
    const file = e.dataTransfer.files[0]
    if (file && file.type.startsWith('image/')) {
      processFile(file)
    }
  }

  const handleDragOver = (e) => {
    e.preventDefault()
  }

  const removeImage = (e) => {
    e.stopPropagation()
    setSelectedFile(null)
    setPreview(null)
    setResult(null)
    if (fileInputRef.current) fileInputRef.current.value = ''
  }

  const analyzeImage = async () => {
    if (!selectedFile) return
    setLoading(true)

    try {
      const formData = new FormData()
      formData.append('file', selectedFile)

      const response = await fetch('http://127.0.0.1:8000/predict', {
        method: 'POST',
        body: formData,
      })

      if (!response.ok) throw new Error('Failed to connect to AI server')

      const data = await response.json()
      setResult(data)
    } catch (error) {
      console.error('Prediction Error:', error)
      alert('Error: Could not reach the AI server. Make sure api.py is running.')
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="app-container">
      <div className="background-blobs">
        <div className="blob blob-1"></div>
        <div className="blob blob-2"></div>
        <div className="blob blob-3"></div>
      </div>

      <nav>
        <div className="logo">
          <span className="icon">🌿</span>
          <span className="text">PotatoDoc</span>
        </div>
      </nav>

      <main>
        <section className="hero">
          <h1>Potato Leaf <span className="gradient-text">Disease Detection</span></h1>
          <p>Upload a clear photo of a potato leaf to get an instant diagnosis powered by Federated Learning AI.</p>
        </section>

        <section className="upload-container">
          <div
            className={`upload-card ${!preview ? '' : 'has-preview'}`}
            onClick={() => !preview && fileInputRef.current.click()}
            onDrop={handleDrop}
            onDragOver={handleDragOver}
          >
            <input
              type="file"
              ref={fileInputRef}
              onChange={handleFileChange}
              accept="image/*"
              hidden
            />

            {!preview ? (
              <div className="upload-content">
                <div className="upload-icon">
                  <svg viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
                    <path d="M12 16V8M12 8L9 11M12 8L15 11M21 15V18C21 18.5304 20.7893 19.0391 20.4142 19.4142C20.0391 19.7893 19.5304 20 19 20H5C4.46957 20 3.96086 19.7893 3.58579 19.4142C3.21071 19.0391 3 18.5304 3 18V15" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" />
                  </svg>
                </div>
                <h3>Drag & Drop Image</h3>
                <p>or click to browse your files</p>
                <span className="file-hint">Supported: JPG, PNG (Max 5MB)</span>
              </div>
            ) : (
              <div className="preview-content">
                <img src={preview} alt="Selected leaf preview" />
                <button className="btn-remove" onClick={removeImage}>✕</button>
                {!result && (
                  <div className="preview-overlay">
                    <button className="btn btn-primary" onClick={(e) => { e.stopPropagation(); analyzeImage() }}>
                      Analyze Leaf
                    </button>
                  </div>
                )}
              </div>
            )}
          </div>
        </section>

        {result && (
          <section className="result-container">
            <div className="result-card">
              <div className="result-header">
                <div className={`status-indicator ${result.prediction === 'Potato Healthy' ? 'healthy' : 'diseased'}`}></div>
                <h2>{result.prediction}</h2>
              </div>

              <div className="confidence-wrapper">
                <div className="confidence-label">Confidence Score</div>
                <div className="progress-bar">
                  <div
                    className="progress-fill"
                    style={{ width: `${result.confidence * 100}%` }}
                  ></div>
                </div>
                <div className="confidence-value">{(result.confidence * 100).toFixed(1)}%</div>
              </div>

              <div className="result-details">
                <strong>Diagnosis:</strong>
                <p>{result.description}</p>
              </div>

              <button className="btn btn-secondary" onClick={removeImage}>New Prediction</button>
            </div>
          </section>
        )}

        {loading && (
          <div className="loading-overlay">
            <div className="loader"></div>
            <p>Processing Image with AI...</p>
          </div>
        )}
      </main>

      <footer>
        <p>&copy; 2026 Potato Leaf Doctor AI. Powered by Federated Learning.</p>
      </footer>
    </div>
  )
}

export default App
