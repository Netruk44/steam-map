
import React, { useState, useEffect, useRef } from 'react';

function App() {
  const [searchTerm, setSearchTerm] = useState('');
  const [searchResults, setSearchResults] = useState([]);
  const [isSearching, setIsSearching] = useState(false);
  const [isAdvancedOpen, setIsAdvancedOpen] = useState(false);
  const [instruction, setInstruction] = useState('');
  const [numResults, setNumResults] = useState(25);
  const [type, setType] = useState('mixed');
  const [searchMode, setSearchMode] = useState('appid');
  const formRef = useRef(null);

  // Azure Host:
  // const API_BASE_URL = 'https://steamvibe-api.azurewebsites.net';

  // Personal Host:
  const API_BASE_URL = 'https://storage.danieltperry.me/steam_search';

  const doSearch = () => {
    setIsSearching(true);

    fetch(`${API_BASE_URL}/get_results?query=${encodeURIComponent(searchTerm)}&instruction=${encodeURIComponent(instruction)}&num_results=${numResults}&type=${type}`)
      .then(response => response.json())
      .then(data => {
        setSearchResults(data)
      })
      .catch(error => console.error('Error:', error))
      .finally(() => setIsSearching(false));
  }

  const doManualSearch = (searchTerm) => {
    setIsSearching(true);
    setSearchTerm(searchTerm);

    fetch(`${API_BASE_URL}/get_results?query=${encodeURIComponent(searchTerm)}&instruction=${encodeURIComponent(instruction)}&num_results=${numResults}&type=${type}`)
      .then(response => response.json())
      .then(data => {
        setSearchResults(data)
      })
      .catch(error => console.error('Error:', error))
      .finally(() => setIsSearching(false));
  }

  const handleSearch = (event) => {
    event.preventDefault();
    doSearch();
  };

  useEffect(() => {
    if (searchResults.length > 0) {
      formRef.current.scrollIntoView({ behavior: 'smooth' });
    }
  }, [searchResults]);

  return (
    <div className="page">
      <header className="hero">
        <div>
          <p className="eyebrow">Embedding-based Steam search demo</p>
          <h1>Find similar games fast</h1>
          <p className="lede">Paste an appid to discover similarly reviewed games, or describe a game you have in mind to find near matches.<br /><br />I built this to help people discover smaller game titles based on the games that they already enjoy playing.</p>
          <details className="tips">
            <summary>How it works</summary>
            <ul>
              <li>I spent a few weeks querying app descriptions and reviews from Steam and used an LLM to create embeddings (fancy numbers) for those texts.</li>
              <li>For app id searches, I search for the embeddings closest to the one for the game you entered.</li>
              <li>For description searches, some instruction is added to your input text then embedded. I then search for embeddings closest to yours.</li>
            </ul>
          </details>
          <div className="meta">
            <img src={process.env.PUBLIC_URL + "/GitHub-logo.png"} style={{ maxWidth: '24px', height: 'auto' }} alt="GitHub logo" />
            <strong>Source:</strong>
            <a href="https://github.com/Netruk44/steam-embedding-search">Netruk44/steam-embedding-search</a>
            <span className="dot">•</span>
            <img src="https://www.danieltperry.me/ico/favicon-32x32.png" style={{ maxWidth: '24px', height: 'auto' }} alt="Site icon" />
            <strong>Dev Journal:</strong> <a href="https://www.danieltperry.me/post/instructor-as-search-engine/">personal site</a>
            <span className="dot">•</span>
            <span>DB updated: <strong>2024-08-21</strong></span>
          </div>
        </div>
      </header>

      <div className="card">
        <div className="tabs">
          <button
            type="button"
            className={`tab ${searchMode === 'appid' ? 'active' : ''}`}
            onClick={() => {
              setSearchMode('appid');
              setSearchTerm('');
            }}
          >
            AppID
          </button>
          <button
            type="button"
            className={`tab ${searchMode === 'description' ? 'active' : ''}`}
            onClick={() => {
              setSearchMode('description');
              setSearchTerm('');
            }}
          >
            Description
          </button>
        </div>

        <div className="tab-panel">
          <form onSubmit={handleSearch} id="search-form" ref={formRef}>
          {searchMode === 'appid' && (
            <>
              <label htmlFor="appid">Enter a Steam AppID</label>
              <input
                id="appid"
                type="text"
                inputMode="numeric"
                pattern="[0-9]*"
                placeholder="e.g. 570 for Dota 2, 730 for CS:GO"
                value={searchTerm}
                onChange={(event) => setSearchTerm(event.target.value)}
              />
              <p className="helper">
                Get the appid from its <a href="https://store.steampowered.com/" target="_blank">Steam store</a> page. Try appids from games you like to surface similarly-reviewed titles.
              </p>
              <p><strong>Example:</strong><br /> https://store.steampowered.com/app/<strong class="appid-example">220</strong>/HalfLife_2/</p>
              <p className="helper" style={{ fontSize: 'small' }}>(If it wasn't clear, the number is the appid.)</p>
            </>
          )}

          {searchMode === 'description' && (
            <>
              <label htmlFor="search">Describe the game you want to find</label>
              <textarea
                id="search"
                rows="5"
                value={searchTerm}
                onChange={(event) => setSearchTerm(event.target.value)}
                placeholder="A cozy farming sim with exploration, light combat, and a strong narrative..."
              />
              <details className="tips" open>
                <summary>Tips for better matches</summary>
                <ul>
                  <li>Long descriptions get better results. One sentence is often not enough.</li>
                  <li>Try describing the vibe, what you do, and what people enjoy.</li>
                  <li>Consider what a short review of the game might say.</li>
                  <li>Perhaps ask an LLM to flesh out your idea into a paragraph and modify it from there.</li>
                </ul>
              </details>
            </>
          )}

          {isAdvancedOpen && (
            <div className="advanced-section">
              <div className="advanced-header">
                <h3>Advanced options</h3>
              </div>
              <label htmlFor="instruction">Instruction</label>
              <input type="text" value={instruction} onChange={(event) => setInstruction(event.target.value)} placeholder="Represent a video game that has a description of:" />
              <div className="advanced-grid">
                <div>
                  <label htmlFor="numResults">Number of Results</label>
                  <input type="number" value={numResults} onChange={(event) => setNumResults(event.target.value)} min="1" max="100" />
                </div>
                <div>
                  <label htmlFor="type">Type</label>
                  <select id="type" value={type} onChange={(event) => setType(event.target.value)}>
                    <option value="all">All</option>
                    <option value="description">Description</option>
                    <option value="review">Review</option>
                    <option value="mixed">Mixed</option>
                  </select>
                </div>
              </div>
            </div>
          )}

          <div className="form-actions">
            <button type="submit" disabled={isSearching}>{isSearching ? 'Searching...' : 'Search'}</button>
            <button type="button" className='secondary' onClick={() => setSearchTerm('')}>Clear</button>
            <button type="button" className='ghost' onClick={() => setIsAdvancedOpen(!isAdvancedOpen)}>
              {isAdvancedOpen ? 'Hide Advanced' : 'Advanced'}
            </button>
          </div>
          </form>
        </div>
        <p className="note"><strong>Note:</strong> First query may take ~45s while things load. Queries after that will be faster.</p>
      </div>

      <section className="results">
        <div className="results-header">
          <h2>Results</h2>
          <p className="results-subhead">{searchResults.length === 0 ? 'No results.' : `Showing ${searchResults.length} games`}</p>
        </div>
        <div className="results-container">
          {searchResults.map((result) => (
              <div className="results-card" key={result.appid}>
                <a href={`https://store.steampowered.com/app/${result.appid}`} target="_blank" rel="noreferrer">
                  <div className="result-info">
                    <img src={`https://cdn.akamai.steamstatic.com/steam/apps/${result.appid}/header.jpg`} alt={`${result.name} header`} />
                    <div>
                      <h3>{result.name}</h3>
                      <span>Match:</span> <span className="score">{(result.score * 100).toFixed(2)}%</span>
                    </div>
                  </div>
                </a>
                <div className="result-navigation">
                  <button className="more-like-this-button" onClick={() => {
                    doManualSearch(result.appid);
                  }}>More like this</button>
                </div>
              </div>
          ))}
        </div>
      </section>
    </div>
  );
}

export default App;
