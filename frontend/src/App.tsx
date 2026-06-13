import { useState, useEffect } from 'react'
import './App.css'

interface Patient {
  patient_id: str;
  vitals: number[];
}

interface SepsisResponse {
  sepsis_prob: number;
  risk_category: string;
}

function App() {
  const [activeTab, setActiveTab] = useState('overview')
  const [patients, setPatients] = useState<any[]>([])
  const [loading, setLoading] = useState(true)

  // Polling the backend for live predictions
  useEffect(() => {
    const fetchPredictions = async () => {
      try {
        // Mocking 3 live patients with random vitals
        const mockPatients = [
          { id: 'PT-1042', name: 'James Wilson', bed: 'ICU-04', vitals: [88, 22, 65, 38.5, 12, 2.5] },
          { id: 'PT-2199', name: 'Sarah Connor', bed: 'ICU-02', vitals: [75, 16, 85, 37.1, 7, 1.2] },
          { id: 'PT-3011', name: 'Robert Chen', bed: 'ICU-07', vitals: [110, 26, 55, 39.2, 18, 4.1] }
        ];

        const updatedPatients = await Promise.all(
          mockPatients.map(async (p) => {
            try {
              const res = await fetch('http://localhost:8000/sepsis', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ patient_id: p.id, vitals: p.vitals })
              });
              if (!res.ok) throw new Error('Backend unavailable');
              const data = await res.json();
              return { ...p, risk: data.risk_category, prob: (data.sepsis_prob * 100).toFixed(1) + '%' };
            } catch (err) {
              return { ...p, risk: 'Unknown', prob: 'N/A' };
            }
          })
        );
        
        setPatients(updatedPatients);
        setLoading(false);
      } catch (e) {
        console.error(e);
      }
    };

    fetchPredictions();
    const interval = setInterval(fetchPredictions, 5000); // Poll every 5s
    return () => clearInterval(interval);
  }, []);

  return (
    <div className="min-h-screen bg-slate-900 text-slate-100 flex flex-col font-sans">
      <header className="px-6 py-4 border-b border-slate-800 bg-slate-900/50 backdrop-blur-md sticky top-0 z-50 flex items-center justify-between">
        <div className="flex items-center gap-3">
          <div className="w-8 h-8 rounded-full bg-gradient-to-tr from-cyan-500 to-blue-500 flex items-center justify-center font-bold shadow-lg shadow-cyan-500/20">
            S
          </div>
          <h1 className="text-xl font-semibold tracking-tight text-white">SEPSYS-AI</h1>
        </div>
        <nav className="flex items-center gap-6 text-sm font-medium text-slate-400">
          <button onClick={() => setActiveTab('overview')} className={`transition-colors ${activeTab === 'overview' ? 'text-cyan-400' : 'hover:text-slate-200'}`}>Overview</button>
          <button onClick={() => setActiveTab('digital_twin')} className={`transition-colors ${activeTab === 'digital_twin' ? 'text-cyan-400' : 'hover:text-slate-200'}`}>Digital Twin</button>
        </nav>
        <div>
          <button className="px-4 py-2 bg-slate-800 hover:bg-slate-700 rounded-lg text-sm font-medium transition-colors border border-slate-700">
            Dr. Smith
          </button>
        </div>
      </header>

      <main className="flex-1 p-8">
        <div className="max-w-7xl mx-auto space-y-8">
          <header>
            <h2 className="text-3xl font-bold text-white tracking-tight">ICU Live Monitor</h2>
            <p className="text-slate-400 mt-1">Real-time tensor inference powered by PyTorch & FastAPI.</p>
          </header>

          {loading ? (
            <div className="text-cyan-400 animate-pulse">Connecting to ML Backend...</div>
          ) : (
            <div className="rounded-2xl border border-slate-800 bg-slate-900/80 overflow-hidden">
              <div className="px-6 py-4 border-b border-slate-800 flex justify-between items-center bg-slate-800/30">
                <h3 className="font-semibold text-white">Patients (Live Updates)</h3>
              </div>
              <div className="divide-y divide-slate-800/50">
                {patients.map((patient, i) => (
                  <div key={i} className="px-6 py-4 flex items-center justify-between hover:bg-slate-800/40 transition-colors cursor-pointer group">
                    <div className="flex items-center gap-4">
                      <div className={`w-2 h-2 rounded-full ${patient.risk === 'High' ? 'bg-rose-500 shadow-[0_0_8px_rgba(244,63,94,0.6)]' : 'bg-emerald-500 shadow-[0_0_8px_rgba(16,185,129,0.6)]'}`}></div>
                      <div>
                        <div className="font-medium text-slate-200 group-hover:text-white transition-colors">{patient.name}</div>
                        <div className="text-xs text-slate-500">ID: {patient.id} • {patient.bed}</div>
                      </div>
                    </div>
                    <div className="flex items-center gap-8">
                      <div className="text-right">
                        <div className="text-xs text-slate-500 mb-1">Sepsis Prob (6h)</div>
                        <div className={`font-semibold ${patient.risk === 'High' ? 'text-rose-400' : 'text-emerald-400'}`}>
                          {patient.prob}
                        </div>
                      </div>
                      <button className="px-3 py-1.5 bg-slate-800 hover:bg-slate-700 text-slate-300 text-xs font-medium rounded-md transition-colors border border-slate-700 group-hover:border-slate-600">
                        View Twin
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      </main>
    </div>
  )
}

export default App
