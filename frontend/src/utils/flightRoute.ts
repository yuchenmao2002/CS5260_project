import type { FlightOption } from '../types'

function airportCodeFromTimestamp(value: string) {
  const [airportCode] = value.split(' ')
  return airportCode || 'Unknown'
}

export function getFlightRouteLabel(flight: FlightOption) {
  // Prefer explicit outbound endpoints — never derive outbound dest from return arrival.
  const outboundOrigin =
    flight.outboundOrigin ||
    flight.fromAirport ||
    (flight.legs[0] ? airportCodeFromTimestamp(flight.legs[0].departure) : null)
  const outboundDestination =
    flight.outboundDestination ||
    flight.toAirport ||
    (flight.legs[0] ? airportCodeFromTimestamp(flight.legs[0].arrival) : null)

  if (outboundOrigin && outboundDestination) {
    return `${outboundOrigin} -> ${outboundDestination}`
  }

  return flight.id
}

/** Client-side Google Flights deep link when bookingUrl is missing. */
export function googleFlightsSearchUrl(flight: FlightOption): string | null {
  if (flight.bookingUrl) {
    return flight.bookingUrl
  }

  const origin =
    flight.outboundOrigin ||
    flight.fromAirport ||
    (flight.legs[0] ? airportCodeFromTimestamp(flight.legs[0].departure) : null)
  const destination =
    flight.outboundDestination ||
    flight.toAirport ||
    (flight.legs[0] ? airportCodeFromTimestamp(flight.legs[0].arrival) : null)
  if (!origin || !destination) {
    return null
  }

  const parts = [
    `Flights from ${origin} to ${destination}`,
    flight.departureDate ? `on ${flight.departureDate}` : '',
    flight.returnDate ? `returning ${flight.returnDate}` : '',
  ].filter(Boolean)
  const currency = encodeURIComponent(flight.currency || 'CNY')
  return `https://www.google.com/travel/flights?q=${encodeURIComponent(parts.join(' '))}&hl=en&curr=${currency}`
}
