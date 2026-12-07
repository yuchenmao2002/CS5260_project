import { useEffect, useState } from 'react'
import type { FlightOption, FlightLeg } from '../types'
import { getAirlineInfo } from '../utils/airlines'

interface FlightCardProps {
  flight: FlightOption
  isBooking?: boolean
  onBook?: (flight: FlightOption) => void
}

function getBookingHost(url?: string) {
  if (!url) return null

  try {
    return new URL(url).hostname.replace(/^www\./, '')
  } catch {
    return null
  }
}

function getStopDetails(leg: FlightLeg) {
  if (leg.stopCount === 0) {
    return null
  }

  if (leg.stopAirports.length > 0) {
    return `Via ${leg.stopAirports.join(', ')}`
  }

  return 'Connection details unavailable'
}

function splitAirportAndTime(value: string) {
  const [airport = 'UNK', ...rest] = value.trim().split(/\s+/)
  return {
    airport,
    time: rest.join(' ') || '--:--',
  }
}

function routeFromLegs(flight: FlightOption) {
  const first = flight.legs[0]
  const last = flight.legs[flight.legs.length - 1]
  const out = first ? splitAirportAndTime(first.departure) : null
  const back = last ? splitAirportAndTime(last.arrival) : null
  return {
    from: flight.fromAirport || out?.airport || '—',
    to: flight.toAirport || (flight.tripType === 'round_trip' && flight.legs.length > 1
      ? splitAirportAndTime(flight.legs[0].arrival).airport
      : back?.airport) || '—',
    departureDate: flight.departureDate || (out?.time !== '--:--' ? out?.time : null) || null,
    returnDate: flight.returnDate || null,
  }
}

function FlightLegView({ leg, label }: { leg: FlightLeg, label?: string }) {
  const airlineMeta = getAirlineInfo(leg.airlineCode)
  const slug = airlineMeta?.slug
  const airlineName = airlineMeta?.name || leg.airlineCode
  const stopDetails = getStopDetails(leg)
  const departureInfo = splitAirportAndTime(leg.departure)
  const arrivalInfo = splitAirportAndTime(leg.arrival)

  const iconUrl = slug ? `/airlines/${slug}/icon.svg` : null
  const logoUrl = slug ? `/airlines/${slug}/logo.svg` : null

  const [imgState, setImgState] = useState<'icon' | 'logo' | 'error'>(
    iconUrl ? 'icon' : logoUrl ? 'logo' : 'error',
  )

  useEffect(() => {
    setImgState(iconUrl ? 'icon' : logoUrl ? 'logo' : 'error')
  }, [iconUrl, logoUrl])

  const currentSrc = imgState === 'icon' ? iconUrl : imgState === 'logo' ? logoUrl : null

  const handleError = () => {
    if (imgState === 'icon' && logoUrl) {
      setImgState('logo')
    } else {
      setImgState('error')
    }
  }

  return (
    <div className="flight-leg">
      {label && <div className="leg-direction-label">{label}</div>}
      <div className="flight-leg-row">
        <div className="flight-header">
          <div className="airline-info">
            <div className="airline-logo-container">
              {currentSrc && imgState !== 'error' ? (
                <img
                  src={currentSrc}
                  alt={`${airlineName} logo`}
                  className="airline-logo"
                  onError={handleError}
                />
              ) : null}
              <div
                className="airline-logo-placeholder"
                style={{ display: imgState === 'error' ? 'flex' : 'none' }}
              >
                {airlineName.charAt(0).toUpperCase()}
              </div>
            </div>
            <div className="airline-copy">
              <span className="airline">{airlineName}</span>
              <span className={`flight-stops flight-stops-inline ${leg.stopCount === 0 ? 'direct' : ''}`}>
                {leg.stops}
              </span>
            </div>
          </div>
        </div>
        <div className="flight-details">
          <div className="flight-endpoint flight-endpoint-departure">
            <span className="flight-airport-code">{departureInfo.airport}</span>
            <span className="flight-time">{departureInfo.time}</span>
          </div>
          <div className="duration-container">
            <span className="duration">{leg.duration}</span>
            <span className="duration-line" aria-hidden="true"></span>
            {stopDetails ? <span className="flight-stop-airports">{stopDetails}</span> : null}
          </div>
          <div className="flight-endpoint flight-endpoint-arrival">
            <span className="flight-airport-code">{arrivalInfo.airport}</span>
            <span className="flight-time">{arrivalInfo.time}</span>
          </div>
        </div>
      </div>
    </div>
  )
}

function FlightSearchEntryCard({
  flight,
  mode,
}: {
  flight: FlightOption
  mode: 'search_entry' | 'budget_estimate'
}) {
  const route = routeFromLegs(flight)
  const tripLabel =
    flight.tripType === 'round_trip'
      ? 'Round trip'
      : flight.tripType === 'one_way'
        ? 'One way'
        : flight.tripType.replace(/_/g, ' ')
  const bookingHost = getBookingHost(flight.bookingUrl) || 'google.com'
  const currency = flight.currency || 'SGD'
  const hasBudget =
    mode === 'budget_estimate' &&
    (Number(flight.price) > 0 || (flight.priceLow != null && flight.priceHigh != null))
  const priceLow = flight.priceLow
  const priceHigh = flight.priceHigh
  const source = flight.priceSource || 'llm_estimate'

  return (
    <div className="flight-card flight-card-search-entry">
      <div className="flight-search-entry-body">
        <div className="flight-search-entry-copy">
          <span className="flight-search-entry-badge">
            {flight.dataMode === 'mock' || flight.quoteStatus === 'mock' || flight.priceSource === 'mock'
              ? '模拟报价（非真实采集）'
              : flight.quoteStatus === 'historical_reference' || flight.dataMode === 'flight_historical_reference'
              ? '历史核实报价（非本轮实时）'
              : hasBudget
                ? '历史参考价'
                : '暂无可靠报价 · Google Flights 入口'}
          </span>
          <div className="flight-search-entry-route" aria-label="Flight route">
            <span className="flight-airport-code">{route.from}</span>
            <span className="flight-search-entry-arrow" aria-hidden="true">
              →
            </span>
            <span className="flight-airport-code">{route.to}</span>
          </div>
          <p className="flight-search-entry-meta">
            <span>{tripLabel}</span>
            {route.departureDate ? <span>出发 {route.departureDate}</span> : null}
            {route.returnDate ? <span>返回 {route.returnDate}</span> : null}
            {hasBudget ? (
              <span className="flight-search-entry-price">
                {priceLow != null && priceHigh != null
                  ? `参考 ${currency} ${priceLow}–${priceHigh}/人`
                  : `参考 ${currency} ${Number.isInteger(flight.price) ? flight.price : flight.price.toFixed(0)}/人`}
              </span>
            ) : null}
          </p>
          <p className="flight-search-entry-note">
            {flight.dataMode === 'mock' || flight.quoteStatus === 'mock' || flight.priceSource === 'mock'
              ? '模拟数据源返回的结果，不是 Google 实时报价，也不会写入历史报价库。'
              : flight.quoteStatus === 'historical_reference' || hasBudget
              ? `可追溯历史报价（来源：${source}；样本 ${flight.sampleCount ?? '—'}）。非本轮实时报价；搜索入口不计入真实航班。`
              : '暂无可靠报价，不会用估算数字填补。可打开 Google Flights 查询。'}
          </p>
        </div>
        {flight.bookingUrl ? (
          <a
            className="book-btn flight-search-entry-cta"
            href={flight.bookingUrl}
            target="_blank"
            rel="noopener noreferrer"
            title={`在 ${bookingHost} 打开查询`}
          >
            打开 Google Flights 查询
          </a>
        ) : (
          <span className="flight-search-entry-missing">暂无可用查询链接</span>
        )}
      </div>
    </div>
  )
}

export function FlightCard({ flight, isBooking = false, onBook }: FlightCardProps) {
  const bookingHost = getBookingHost(flight.bookingUrl)
  const isSearchEntry =
    flight.dataMode === 'flight_search_entry' || flight.quoteStatus === 'search_entry'
  const isHistoricalOrUnavailable =
    flight.dataMode === 'flight_budget_estimate' ||
    flight.dataMode === 'flight_page_reference' ||
    flight.dataMode === 'flight_historical_reference' ||
    flight.dataMode === 'flight_unavailable' ||
    flight.quoteStatus === 'historical_reference' ||
    flight.quoteStatus === 'unavailable' ||
    (flight.quoteStatus === 'estimated' && (!flight.legs || flight.legs.length === 0))

  if (isSearchEntry || isHistoricalOrUnavailable) {
    return (
      <FlightSearchEntryCard
        flight={flight}
        mode={isHistoricalOrUnavailable ? 'budget_estimate' : 'search_entry'}
      />
    )
  }

  return (
    <div className="flight-card">
      <div className="flight-card-body">
        <div className="flight-legs">
          {flight.legs.map((leg, index) => {
            let label = undefined
            if (flight.tripType === 'round_trip' && flight.legs.length === 2) {
              label = index === 0 ? 'Outbound' : 'Return'
            } else if (flight.tripType === 'multi_city' || flight.legs.length > 1) {
              label = `Leg ${index + 1}`
            }
            return (
              <div key={index} className="flight-leg-container">
                {index > 0 && <div className="leg-divider"></div>}
                <FlightLegView leg={leg} label={label} />
              </div>
            )
          })}
        </div>
        <div className="flight-price-action">
          {flight.dataMode === 'mock' || flight.quoteStatus === 'mock' || flight.priceSource === 'mock' ? (
            <span className="flight-search-entry-badge">模拟报价</span>
          ) : null}
          <span className="price">
            {flight.currency || 'SGD'} {flight.price}
          </span>
          <button
            className="book-btn"
            type="button"
            onClick={() => onBook?.(flight)}
            disabled={isBooking}
            title={
              bookingHost
                ? `Open Google Flights search on ${bookingHost}`
                : 'Open Google Flights search'
            }
          >
            <span>Book Now</span>
          </button>
        </div>
      </div>
    </div>
  )
}
