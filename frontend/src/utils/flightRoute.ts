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
