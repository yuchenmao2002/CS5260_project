import { FlightFilters } from './FlightFilters'
import type { AttractionPlace, FilterTag, FlightOption, HotelStay, ItineraryPlan } from '../types'

interface TripResultsProps {
  itinerary?: ItineraryPlan
  hotels?: HotelStay[]
  attractions?: AttractionPlace[]
  flights?: FlightOption[]
  filtersRef?: React.Ref<HTMLDivElement>
  onToggleTag?: (tag: FilterTag, isActive: boolean) => void
  onBookFlight?: (flight: FlightOption) => void
  bookingState?: Record<string, boolean>
}

function formatWhen(value?: string | null) {
  if (!value) return null
  const parsed = new Date(value)
  if (Number.isNaN(parsed.getTime())) {
    return value
  }
  return parsed.toLocaleString()
}

function itineraryModeLabel(plan: ItineraryPlan) {
  if (plan.dataMode === 'llm_suggestion' || !plan.dataMode) {
    const when = formatWhen(plan.generatedAt || plan.searchedAt)
    return when ? `行程建议 · 生成于 ${when}` : '行程建议'
  }
  const when = formatWhen(plan.searchedAt)
  return when ? `${plan.dataMode} · ${when}` : plan.dataMode
}

function hotelModeLabel(hotel: HotelStay) {
  if (hotel.dataMode === 'mock' || hotel.quoteStatus === 'mock' || hotel.priceSource === 'mock') {
    return hotel.quoteStatus === 'unavailable' ? '模拟数据源无报价' : '模拟报价'
  }
  if (hotel.quoteStatus === 'quoted' || hotel.quoteStatus === 'live_quote' || hotel.dataMode === 'live_hotel_quote') {
    const when = formatWhen(hotel.searchedAt)
    return when ? `实时报价 · ${when}` : '实时报价'
  }
  if (hotel.quoteStatus === 'historical_reference' || hotel.dataMode === 'hotel_historical_reference') {
    return '历史参考价'
  }
  if (hotel.dataMode === 'hotel_search_entry' || hotel.quoteStatus === 'search_entry') {
    return '预订入口'
  }
  const source =
    hotel.priceSource === 'historical_reference'
      ? '历史参考价'
      : hotel.priceSource === 'llm_estimate'
        ? '预算估算'
        : '参考价'
  const when = formatWhen(hotel.searchedAt)
  return when ? `${source} · ${when}` : source
}

function attractionModeLabel(place: AttractionPlace) {
  if (place.dataMode === 'local_catalog' || place.is5A) {
    const catalog = formatWhen(place.catalogUpdatedAt)
    const queried = formatWhen(place.searchedAt)
    if (catalog && queried) {
      return `本地官方名录（更新 ${catalog}）· 本轮查询 ${queried}`
    }
    if (queried) return `本地官方名录 · 本轮查询 ${queried}`
    return '本地官方名录'
  }
  const when = formatWhen(place.searchedAt)
  return when ? `景点信息 · ${when}` : '景点信息'
}

function flightModeLabel(flights: FlightOption[]) {
  const first = flights[0]
  if (!first) return '航班'
  if (first.dataMode === 'mock' || first.quoteStatus === 'mock' || first.priceSource === 'mock') {
    return first.quoteStatus === 'unavailable' ? '模拟数据源无报价' : '模拟报价'
  }
  if (first.quoteStatus === 'live_quote' || first.dataMode === 'live_flight_quote') {
    return '实时报价'
  }
  if (first.quoteStatus === 'historical_reference' || first.dataMode === 'flight_historical_reference') {
    return '历史参考价'
  }
  if (
    first.quoteStatus === 'unavailable' ||
    first.dataMode === 'flight_unavailable' ||
    first.dataMode === 'flight_search_entry' ||
    first.quoteStatus === 'search_entry'
  ) {
    return '预订入口'
  }
  return '航班结果'
}

function flightSectionTitle(flights: FlightOption[]) {
  const first = flights[0]
  const origin = first?.outboundOrigin || first?.fromAirport
  const destination = first?.outboundDestination || first?.toAirport
  if (origin && destination) {
    return `${origin} → ${destination} 机票`
  }
  return 'Flights'
}

function formatPrice(hotel: HotelStay) {
  if (hotel.priceLow != null && hotel.priceHigh != null) {
    const cur = hotel.currency ? `${hotel.currency} ` : ''
    const low = Number.isInteger(hotel.priceLow) ? hotel.priceLow.toString() : hotel.priceLow.toFixed(0)
    const high = Number.isInteger(hotel.priceHigh) ? hotel.priceHigh.toString() : hotel.priceHigh.toFixed(0)
    const tag =
      hotel.quoteStatus === 'quoted'
        ? ''
        : hotel.priceSource === 'llm_estimate' || hotel.dataMode === 'hotel_budget_estimate'
          ? ' (非实时预算估算)'
          : ' (非实时参考价)'
    return `${cur}${low}–${high} / night${tag}`
  }
  if (hotel.pricePerNight == null) {
    if (hotel.dataMode === 'mock' || hotel.quoteStatus === 'mock' || hotel.priceSource === 'mock') {
      return '模拟数据源无报价'
    }
    return hotel.quoteStatus === 'search_entry' ? '打开预订网站查看实时价格' : 'Price on booking site'
  }
  const amount = Number.isInteger(hotel.pricePerNight)
    ? hotel.pricePerNight.toString()
    : hotel.pricePerNight.toFixed(2)
  const tag =
    hotel.dataMode === 'mock' || hotel.quoteStatus === 'mock' || hotel.priceSource === 'mock'
      ? ' (模拟报价)'
      : hotel.quoteStatus === 'historical_reference' || hotel.dataMode === 'hotel_historical_reference'
        ? ' (历史参考价)'
      : hotel.quoteStatus === 'quoted' || hotel.quoteStatus === 'live_quote'
      ? ''
      : hotel.quoteStatus === 'estimated' ||
          hotel.dataMode === 'hotel_reference' ||
          hotel.dataMode === 'hotel_budget_estimate' ||
          hotel.dataMode === 'budget_estimate'
        ? ' (非实时参考价)'
        : ''
  return `${hotel.currency ? `${hotel.currency} ` : ''}${amount} / night${tag}`
}

function formatMeta(hotel: HotelStay) {
  const bits: string[] = []
  if (hotel.stars != null) {
    bits.push(`${hotel.stars}-star`)
  }
  if (hotel.guestRating != null) {
    bits.push(`Guest ${hotel.guestRating}/5`)
  }
  return bits.join(' · ')
}

function sourceLabel(url: string) {
  try {
    return new URL(url).hostname.replace(/^www\./, '')
  } catch {
    return url
  }
}

function slotLabel(slot: 'morning' | 'afternoon' | 'evening', chinese: boolean) {
  if (!chinese) {
    return slot === 'morning' ? 'Morning' : slot === 'afternoon' ? 'Afternoon' : 'Evening'
  }
  return slot === 'morning' ? '上午' : slot === 'afternoon' ? '下午' : '晚上'
}

function looksChinese(plan: ItineraryPlan) {
  const sample = `${plan.summary || ''} ${plan.days?.[0]?.morning || ''} ${plan.destination || ''}`
  return /[\u4e00-\u9fff]/.test(sample)
}

export function TripResults({
  itinerary,
  hotels,
  attractions,
  flights,
  filtersRef,
  onToggleTag,
  onBookFlight,
  bookingState,
}: TripResultsProps) {
  const mapAttractions = (attractions || []).filter(
    (item) =>
      item.geoStatus === 'resolved' &&
      item.latitude != null &&
      item.longitude != null,
  )
  const mapEmbedUrl =
    mapAttractions.length > 0
      ? (() => {
          const lats = mapAttractions.map((item) => Number(item.latitude))
          const lons = mapAttractions.map((item) => Number(item.longitude))
          const minLat = Math.min(...lats) - 0.05
          const maxLat = Math.max(...lats) + 0.05
          const minLon = Math.min(...lons) - 0.05
          const maxLon = Math.max(...lons) + 0.05
          return `https://www.openstreetmap.org/export/embed.html?bbox=${minLon}%2C${minLat}%2C${maxLon}%2C${maxLat}&layer=mapnik`
        })()
      : null

  const chineseItinerary = itinerary ? looksChinese(itinerary) : false

  return (
    <div className="trip-results">
      {itinerary ? (
        <section className="trip-card" aria-label="Itinerary">
          <div className="trip-card-header">
            <h3>{itinerary.destination} itinerary</h3>
            <span>{itineraryModeLabel(itinerary)}</span>
          </div>
          <p className="trip-summary">{itinerary.summary}</p>
          {itinerary.weather && !itinerary.summary.includes(itinerary.weather) ? (
            <p className="trip-weather">{itinerary.weather}</p>
          ) : null}
          <div className="itinerary-days">
            {itinerary.days.map((day) => (
              <article key={day.day} className="itinerary-day">
                <h4>
                  <span className="itinerary-day-title">{day.title}</span>
                  {day.date && !day.title.includes(day.date) ? (
                    <span className="itinerary-day-date">{day.date}</span>
                  ) : null}
                </h4>
                <p>
                  <strong>{slotLabel('morning', chineseItinerary)}.</strong> {day.morning}
                </p>
                <p>
                  <strong>{slotLabel('afternoon', chineseItinerary)}.</strong> {day.afternoon}
                </p>
                <p>
                  <strong>{slotLabel('evening', chineseItinerary)}.</strong> {day.evening}
                </p>
                {day.notes ? <p className="trip-note">{day.notes}</p> : null}
              </article>
            ))}
          </div>
          {itinerary.note ? <p className="trip-note">{itinerary.note}</p> : null}
          {itinerary.sources && itinerary.sources.length > 0 ? (
            <div className="trip-sources">
              {itinerary.sources.map((source) => (
                <a key={source} href={source} target="_blank" rel="noopener noreferrer">
                  {sourceLabel(source)}
                </a>
              ))}
            </div>
          ) : null}
        </section>
      ) : null}

      {hotels && hotels.length > 0 ? (
        <section className="trip-card" aria-label="Hotels">
          <div className="trip-card-header">
            <h3>Hotels</h3>
            <span>{hotelModeLabel(hotels[0])}</span>
          </div>
          <div className="hotel-list">
            {hotels.map((hotel) => {
              const googleUrl = hotel.googleHotelsUrl || hotel.bookingUrl
              const bookingUrl = hotel.bookingComUrl
              return (
                <article key={hotel.id} className="hotel-card">
                  <div className="hotel-copy">
                    <h4>{hotel.name}</h4>
                    <p className="hotel-price">{formatPrice(hotel)}</p>
                    {hotel.stayTotalLow != null && hotel.stayTotalHigh != null ? (
                      <p className="hotel-meta">
                        总住宿预算约 {hotel.currency ? `${hotel.currency} ` : ''}
                        {hotel.stayTotalLow}–{hotel.stayTotalHigh}
                        {hotel.nights != null ? ` · ${hotel.nights} 晚` : ''}
                      </p>
                    ) : null}
                    {formatMeta(hotel) ? <p className="hotel-meta">{formatMeta(hotel)}</p> : null}
                    {(hotel.checkIn || hotel.checkOut) ? (
                      <p className="trip-note">
                        {hotel.checkIn || '—'} → {hotel.checkOut || '—'}
                        {hotel.travelers != null ? ` · ${hotel.travelers} 人` : ''}
                      </p>
                    ) : null}
                    {hotel.area ? <p className="trip-note">Area: {hotel.area}</p> : null}
                    {hotel.priceSource ? (
                      <p className="trip-note">来源: {hotel.priceSource}</p>
                    ) : null}
                    {hotel.summary ? <p>{hotel.summary}</p> : null}
                  </div>
                  <div className="hotel-actions">
                    {googleUrl ? (
                      <a className="hotel-book" href={googleUrl} target="_blank" rel="noopener noreferrer">
                        Google Hotels
                      </a>
                    ) : null}
                    {bookingUrl ? (
                      <a className="hotel-book hotel-book-secondary" href={bookingUrl} target="_blank" rel="noopener noreferrer">
                        Booking.com
                      </a>
                    ) : null}
                  </div>
                </article>
              )
            })}
          </div>
        </section>
      ) : null}

      {attractions && attractions.length > 0 ? (
        <section className="trip-card" aria-label="Attractions">
          <div className="trip-card-header">
            <h3>Attractions</h3>
            <span>{attractionModeLabel(attractions[0])}</span>
          </div>
          {mapEmbedUrl ? (
            <div className="attraction-map">
              <iframe
                title="Attraction map"
                src={mapEmbedUrl}
                loading="lazy"
                referrerPolicy="no-referrer-when-downgrade"
              />
              <a
                className="hotel-source"
                href={mapAttractions[0]?.mapUrl || 'https://www.openstreetmap.org/'}
                target="_blank"
                rel="noopener noreferrer"
              >
                Open map
              </a>
            </div>
          ) : null}
          <div className="attraction-list">
            {attractions.map((place) => (
              <article key={place.id} className="attraction-card">
                <div className="hotel-copy">
                  <h4>
                    {place.name}
                    {place.is5A ? <span className="badge-5a">5A</span> : null}
                  </h4>
                  {place.is5A ? (
                    <p className="hotel-meta">
                      {[place.region, place.designationYear ? `Rated ${place.designationYear}` : null]
                        .filter(Boolean)
                        .join(' · ')}
                    </p>
                  ) : null}
                  {place.distanceKm != null ? (
                    <p className="trip-note">{place.distanceKm} km from center</p>
                  ) : null}
                  {place.mapTargetLabel ? (
                    <p className="trip-note">{place.mapTargetLabel}</p>
                  ) : null}
                  {place.summary ? <p>{place.summary}</p> : null}
                  <div className="trip-sources">
                    {place.mapUrl && place.geoStatus === 'resolved' ? (
                      <a href={place.mapUrl} target="_blank" rel="noopener noreferrer">
                        Map
                      </a>
                    ) : null}
                    {!place.mapUrl && place.searchMapUrl ? (
                      <a href={place.searchMapUrl} target="_blank" rel="noopener noreferrer">
                        Search on Map
                      </a>
                    ) : null}
                    {place.officialUrl ? (
                      <a href={place.officialUrl} target="_blank" rel="noopener noreferrer">
                        Official
                      </a>
                    ) : null}
                    {place.wikiUrl && /wikipedia\.org/i.test(place.wikiUrl) ? (
                      <a href={place.wikiUrl} target="_blank" rel="noopener noreferrer">
                        Wikipedia
                      </a>
                    ) : null}
                    {place.wikiUrl && !/wikipedia\.org/i.test(place.wikiUrl) && !place.officialUrl ? (
                      <a href={place.wikiUrl} target="_blank" rel="noopener noreferrer">
                        Source
                      </a>
                    ) : null}
                  </div>
                </div>
              </article>
            ))}
          </div>
        </section>
      ) : null}

      {flights && flights.length > 0 ? (
        <section className="trip-card trip-card-flights" aria-label="Flights" ref={filtersRef}>
          <div className="trip-card-header">
            <h3>{flightSectionTitle(flights)}</h3>
            <span>{flightModeLabel(flights)}</span>
          </div>
          <FlightFilters
            flights={flights}
            onToggleTag={onToggleTag}
            bookingState={bookingState}
            onBookFlight={onBookFlight}
          />
        </section>
      ) : null}
    </div>
  )
}
