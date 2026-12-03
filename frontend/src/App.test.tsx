import { render, screen } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import { MemoryRouter } from 'react-router-dom'
import App from './App'

describe('App', () => {
  it('renders layout, project title and navigation', () => {
    render(<MemoryRouter><App /></MemoryRouter>)
    expect(screen.getAllByText(/FraudGuard AI/i).length).toBeGreaterThan(0)
    expect(screen.getByRole('complementary', { name: /sidebar navigation/i })).toBeInTheDocument()
    expect(screen.getByRole('heading', { name: /dashboard/i })).toBeInTheDocument()
    expect(screen.getByRole('link', { name: /fraud detection/i })).toBeInTheDocument()
  })
})

