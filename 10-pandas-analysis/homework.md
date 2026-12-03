# Homework: Course 10, Data Analysis with Pandas

One block per lesson. Read the lesson first, then do the task.

## 01. Series and DataFrames

Lesson: [01-series-and-dataframes.md](01-series-and-dataframes.md)

Recreate the `sales` DataFrame above. Then:

1. Print just the `item` column.
2. Add a column called `is_drink` that is `True` for every item except `"muffin"`. (Hint: `sales["item"] != "muffin"` returns a Series of True/False values.)
3. Print `sales.shape` before and after adding the column. Which number changed, and why?

## 02. Loading and Inspecting Data

Lesson: [02-loading-and-inspecting.md](02-loading-and-inspecting.md)

Save the CSV text above as `sales.csv`, then:

1. Load it and confirm with `info()` that `price` is a float and `qty` is an int.
2. Use `describe()` to find the average price. Does it match what you'd compute by hand?
3. Run `value_counts()` on the `size` column. Which size appears most often?

## 03. Selection and Filtering

Lesson: [03-selection-and-filtering.md](03-selection-and-filtering.md)

Starting from the `sales` DataFrame:

1. Select just the rows where `size` is `"L"`. How many are there?
2. Use `iloc` to grab the first two rows and only the first three columns.
3. Write one expression that keeps rows where the item is a latte **and** the quantity is greater than 1. Then rewrite the item condition using `.isin`.

## 04. Cleaning and Missing Data

Lesson: [04-cleaning-and-missing-data.md](04-cleaning-and-missing-data.md)

Recreate the messy `sales` DataFrame above, then:

1. Convert `price` to a float and confirm with `info()`.
2. Report how many missing values each column has. Fill the missing `qty` with the column's median and the missing `size` with `"Unknown"`.
3. Lowercase the `item` column, then run `drop_duplicates`. How many rows remain, and which row got removed?

## 05. GroupBy and Aggregation

Lesson: [05-groupby-and-aggregation.md](05-groupby-and-aggregation.md)

Using the `sales` DataFrame:

1. Compute total `qty` sold per `item`. Which item moved the most units?
2. Group by `size` and find the average `price` for each size.
3. Use named aggregation to produce, per `item`, a table with `total_revenue` (sum of revenue) and `num_sales` (count of rows). Sort it so the top earner is first.

## 06. Merging and Reshaping

Lesson: [06-merging-and-reshaping.md](06-merging-and-reshaping.md)

Using `sales` and `items` from the top of the lesson:

1. Left-join `items` onto `sales`. Which item ends up with a `NaN` category, and why?
2. Create `jan` and `feb` sales tables and `concat` them into one, with clean 0-based row numbers.
3. Take the `long` table, `pivot` it to wide (items as rows, months as columns), then `melt` it back to long. Do you recover the original?

## 06b. Datetime and Time Series

Lesson: [06b-datetime-and-timeseries.md](06b-datetime-and-timeseries.md)

Using the `sales` DataFrame above:

1. Parse `ts` with `pd.to_datetime`, then add columns for `hour` and `day_name()`. In which hour does the shop see the most sales?
2. Set `ts` as the index, sort it, and select only the rows from January 2024 with `.loc`.
3. Resample daily revenue to a total per day, then compute a 3-day rolling mean of that daily series. Explain why the first two values are `NaN`.

## 07. Plotting and EDA

Lesson: [07-plotting-and-eda.md](07-plotting-and-eda.md)

Using the `sales` DataFrame:

1. Make a bar chart of total `qty` sold per `item`. Which item's bar is tallest?
2. Plot a histogram of `price` with 4 bins. Are prices spread out or clustered?
3. Compute `corr()` on `price`, `qty`, and `revenue`. Which pair is most strongly correlated, and does that make intuitive sense given how `revenue` is defined?

## 07b. Performance and File Formats

Lesson: [07b-performance-and-file-formats.md](07b-performance-and-file-formats.md)

Using the million-row `df` from the top of the lesson:

1. Time `df["price"] * df["qty"]` against the same calculation with `df.apply(..., axis=1)`. Roughly how many times faster is vectorization?
2. Check `df["city"].memory_usage(deep=True)` before and after `.astype("category")`. How much memory did you save?
3. Save `df` as both CSV and Parquet, compare the file sizes with `os.path.getsize`, then time loading each back. Confirm the Parquet version keeps your `category` dtype but the CSV version doesn't.
