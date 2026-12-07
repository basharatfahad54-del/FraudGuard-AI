import { Navigate, Route, Routes } from 'react-router-dom'
import Layout from './components/Layout'
import Overview from './pages/Overview'
import Dashboard from './pages/Dashboard'
import FraudPrediction from './pages/FraudPrediction'
import BatchScanner from './pages/BatchScanner'
import Analytics from './pages/Analytics'
import HistoryPage from './pages/History'
import About from './pages/About'

export default function App() {
  return (
    <Routes>
      <Route element={<Layout />}>
        <Route index element={<Overview />} />
        <Route path="/dashboard" element={<Dashboard />} />
        <Route path="/predict" element={<FraudPrediction />} />
        <Route path="/batch" element={<BatchScanner />} />
        <Route path="/analytics" element={<Analytics />} />
        <Route path="/history" element={<HistoryPage />} />
        <Route path="/about" element={<About />} />
        <Route path="/detect" element={<Navigate to="/predict" replace />} />
        <Route path="/compare" element={<Navigate to="/analytics" replace />} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Route>
    </Routes>
  )
}
