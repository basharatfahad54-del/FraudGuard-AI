import { render, screen } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import { MemoryRouter } from 'react-router-dom'
import App from './App'

describe('App', () => {
  it('renders workspace shell and primary navigation', () => {
    render(<MemoryRouter><App /></MemoryRouter>)
    expect(screen.getAllByText(/FraudGuard/i).length).toBeGreaterThan(0)
    const sidebar = screen.getByRole('complementary', { name: /sidebar navigation/i })
    expect(sidebar).toBeInTheDocument()
    expect(screen.getByRole('link', { name: /^overview$/i })).toBeInTheDocument()
    expect(screen.getByRole('link', { name: /^fraud prediction$/i })).toBeInTheDocument()
    expect(screen.getByRole('link', { name: /^batch scanner$/i })).toBeInTheDocument()
    expect(screen.getByRole('link', { name: /^analytics$/i })).toBeInTheDocument()
    expect(screen.getByRole('link', { name: /^prediction history$/i })).toBeInTheDocument()
    expect(screen.getByRole('link', { name: /^about the project$/i })).toBeInTheDocument()
  })

  it('renders overview hero on home route', () => {
    render(<MemoryRouter initialEntries={['/']}><App /></MemoryRouter>)
    expect(screen.getByText(/Turn transaction signals into/i)).toBeInTheDocument()
    expect(screen.getByRole('link', { name: /explore dashboard/i })).toBeInTheDocument()
  })
})
