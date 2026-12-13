def solve(**kwargs):
    """
    Solves an instance of the Period Vehicle Routing Problem.

    Input kwargs includes:
      - depot: dict with keys:
            "id": int, always 0.
            "x": float, the x-coordinate.
            "y": float, the y-coordinate.
      - customers: list of dictionaries (with customer id ≠ 0) having keys:
            "id": int, the customer id.
            "x": float, the x-coordinate.
            "y": float, the y-coordinate.
            "demand": numeric, the customer demand.
            "schedules": list of candidate schedules, each a list (of length period_length) with binary entries.
      - vehicles_per_day: list of ints (length period_length) indicating the number of vehicles available each day.
      - vehicle_capacity: numeric, the capacity of each vehicle.
      - period_length: int, the number of days in the planning period.

    The solution must decide:
      1. Which service schedule (from the candidate schedules) is selected for each customer.
      2. For each day (days are 1-indexed), the daily tours: a list of tours—one per available vehicle.
         Each tour is a continuous route that starts at the depot (0), visits some customers (each exactly once),
         and returns to the depot. The depot may only appear as the first and last vertex in each tour.
         The number of tours for day d must be exactly equal to vehicles_per_day[d-1].

    The returned solution is a dictionary containing:
      - "selected_schedules": dict mapping each customer id (integer) to the chosen schedule (a list of binary integers).
      - "tours": dict mapping day (an integer between 1 and period_length) to a list of tours.
                 Each tour is a list of vertex ids (integers), starting and ending at the depot (id 0).
    """
    # ------------------------------

    return {
        "selected_schedules": ...,
        "tours": ...
    }
