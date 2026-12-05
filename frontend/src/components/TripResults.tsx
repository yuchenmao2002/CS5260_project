import type { HotelStay, ItineraryPlan } from '../types'

interface TripResultsProps {
  itinerary?: ItineraryPlan
  hotels?: HotelStay[]
}

function formatSearchedAt(value: string) {
  const parsed = new Date(value)
  if (Number.isNaN(parsed.getTime())) {
    return value
  }
  return parsed.toLocaleString()
}

function formatPrice(hotel: HotelStay) {
  if (hotel.pricePerNight == null) {
    return 'Price on booking site'
  }
  const amount = Number.isInteger(hotel.pricePerNight)
    ? hotel.pricePerNight.toString()
    : hotel.pricePerNight.toFixed(2)
  return `${hotel.currency ? `${hotel.currency} ` : ''}${amount} / night`
}

function sourceLabel(url: string) {
  try {
    return new URL(url).hostname.replace(/^www\./, '')
  } catch {
    return url
  }
}

export function TripResults({ itinerary, hotels }: TripResultsProps) {
  return (
    <div className="trip-results">
      {itinerary ? (
        <section className="trip-card" aria-label="Itinerary">
          <div className="trip-card-header">
            <h3>{itinerary.destination} itinerary</h3>
            <span>Live search {formatSearchedAt(itinerary.searchedAt)}</span>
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
                <p><strong>Morning.</strong> {day.morning}</p>
                <p><strong>Afternoon.</strong> {day.afternoon}</p>
                <p><strong>Evening.</strong> {day.evening}</p>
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
            <span>Live search {formatSearchedAt(hotels[0].searchedAt)}</span>
          </div>
          <div className="hotel-list">
            {hotels.map((hotel) => (
              <article key={hotel.id} className="hotel-card">
                <div className="hotel-copy">
                  <h4>{hotel.name}</h4>
                  <p className="hotel-price">{formatPrice(hotel)}</p>
                  {hotel.area ? <p className="trip-note">Area: {hotel.area}</p> : null}
                  {hotel.summary ? <p>{hotel.summary}</p> : null}
                  {hotel.sourceUrl ? (
                    <a className="hotel-source" href={hotel.sourceUrl} target="_blank" rel="noopener noreferrer">
                      {sourceLabel(hotel.sourceUrl)}
                    </a>
                  ) : null}
                </div>
                <a className="hotel-book" href={hotel.bookingUrl} target="_blank" rel="noopener noreferrer">
                  Book stay
                </a>
              </article>
            ))}
          </div>
        </section>
      ) : null}
    </div>
  )
}
