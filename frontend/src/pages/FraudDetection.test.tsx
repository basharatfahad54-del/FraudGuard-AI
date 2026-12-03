import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it, vi, beforeEach } from 'vitest'
import { MemoryRouter } from 'react-router-dom'
import FraudDetection from './FraudDetection'

const predictMock = vi.fn()

vi.mock('../services/api', () => ({
  ApiError: class ApiError extends Error { status = 0 },
  api: { predict: (...args: unknown[]) => predictMock(...args) },
}))

function renderPage() {
  return render(<MemoryRouter><FraudDetection /></MemoryRouter>)
}

const FEATURES = ['Time', ...Array.from({ length: 28 }, (_, i) => `V${i + 1}`), 'Amount']

describe('FraudDetection', () => {
  beforeEach(() => { predictMock.mockReset() })

  it('renders all required fields with accessible labels', () => {
    renderPage()
    for (const f of FEATURES) {
      expect(screen.getByLabelText(new RegExp(`^${f}$`, 'i'))).toBeInTheDocument()
    }
  })

  it('blocks submission when fields are empty (validation)', async () => {
    const user = userEvent.setup()
    renderPage()
    await user.click(screen.getByRole('button', { name: /^predict$/i }))
    expect(screen.getByText(/please fix validation errors/i)).toBeInTheDocument()
    expect(predictMock).not.toHaveBeenCalled()
  })

  it('rejects negative Amount', async () => {
    const user = userEvent.setup()
    renderPage()
    await user.type(screen.getByLabelText(/^Amount$/i), '-5')
    await user.click(screen.getByRole('button', { name: /^predict$/i }))
    expect(screen.getByText(/must be .*0/i)).toBeInTheDocument()
    expect(predictMock).not.toHaveBeenCalled()
  })

  it('submits valid transaction and shows result', async () => {
    predictMock.mockResolvedValue({
      request_id: 'r1', model_name: 'Random Forest', model_version: '1.0.0',
      predicted_class: 0, label: 'Legitimate', probability: 0.02, threshold: 0.5, disclaimer: 'x',
    })
    const user = userEvent.setup()
    renderPage()
    for (const f of FEATURES) {
      await user.type(screen.getByLabelText(new RegExp(`^${f}$`, 'i')), '0')
    }
    await user.click(screen.getByRole('button', { name: /^predict$/i }))
    await waitFor(() => expect(predictMock).toHaveBeenCalledTimes(1))
    expect((await screen.findAllByText(/legitimate/i)).length).toBeGreaterThan(0)
  })
})
