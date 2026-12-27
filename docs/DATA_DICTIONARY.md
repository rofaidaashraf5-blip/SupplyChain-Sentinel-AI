# Data Dictionary

## Source: DataCo Smart Supply Chain (real)

| Column (source) | Type | Used as | Notes |
|---|---|---|---|
| Order Id | int | `orders.order_id` | 65,752 unique orders |
| Order Item Id | int | `shipments.shipment_id` | one row per line item |
| order date (DateOrders) | datetime | `shipments.order_date` | 2015-01-01 to 2018-01-31 |
| shipping date (DateOrders) | datetime | `shipments.shipping_date` | post-delivery, never a feature |
| Days for shipment (scheduled) | int | `days_scheduled` | known at order time |
| Days for shipping (real) | int | `days_real` | regression target |
| Delivery Status | str | `delivery_status` | Advance shipping / Late delivery / Shipping on time / Canceled |
| Late_delivery_risk | 0/1 | `is_late` | classification target, equals `Delivery Status == 'Late delivery'` |
| Shipping Mode | str | `shipping_mode` | dominant driver of lateness |
| Order Item Quantity | int | `quantity` | |
| Order Item Product Price | float | `unit_price` | |
| Sales / Order Profit Per Order | float | `sales`, `profit` | |
| Order Item Discount Rate | float | `discount_rate` | |
| Category Name / Department Name | str | `category`, `department` | |
| Market / Order Region / Order Country | str | `market`, `region`, `country` | |
| Product Card Id / Product Name | int/str | `products` | 118 products |
| Customer Email/Password/Name/Street | - | **dropped** | PII, never read |

Derived columns: `delay_days = days_real - days_scheduled`; `price_per_unit = sales / quantity`;
`margin = profit / sales`.

## Platform tables

### suppliers (synthetic)
`supplier_id` PK, `name`, `country`, `region`, `category`, `tier` (1-3), `capacity_units_month`,
`unit_cost_index` (1.00 = market average), `lead_time_days_promised`, `quality_certifications`,
`years_active`, `is_synthetic`.

### supplier_monthly (synthetic panel, training grain for Module 1)
`supplier_id`, `month`, `orders_received`, `on_time_rate`, `defect_rate`, `avg_lead_time_days`,
`lead_time_std_days`, `price_index`, `fill_rate`, `capacity_utilisation`, `disruption_events`,
`disruption_next_month` (label: a disruption in month t+1), `is_synthetic`.

### shipments (real)
`shipment_id` PK, `order_id` FK, `product_card_id` FK, `order_date`, `shipping_date`, `days_scheduled`,
`days_real`, `delay_days`, `is_late`, `delivery_status`, `shipping_mode`, `quantity`, `unit_price`,
`sales`, `profit`, `discount_rate`, `market`, `region`, `department`, `category`, `is_synthetic`.

### orders (real)
`order_id` PK, `order_date`, `market`, `region`, `country`, `customer_segment`, `order_status`,
`shipping_mode`, `item_count`, `total_sales`, `total_profit`.

### products (real)
`product_card_id` PK, `name`, `category`, `department`, `unit_price`, `is_synthetic`.

### demand_history (real)
`product_card_id`, `demand_date`, `units`, `revenue` - product-day demand aggregated from order lines.

### inventory_snapshots (synthetic)
`product_card_id`, `snapshot_date` (weekly), `on_hand`, `in_transit`, `reorder_point`, `safety_stock`,
`lead_time_days`, `unit_cost`, `is_synthetic`.

### risk_scores
`entity_type` (supplier | product), `entity_id`, `score_date`, `supplier_component`,
`shipment_component`, `inventory_component` (NULL when no records exist for that signal),
`combined_score`, `risk_category`, `components` (JSON: values, weights, types, thresholds), `model_version`.

### alerts
`alert_type`, `severity`, `entity_type`, `entity_id`, `message`, `details` (JSON), `status`, `created_at`.

### anomalies
`entity_type`, `entity_id`, `detected_on`, `method`, `score`, `is_anomaly`, `reasons` (JSON list of
deviating features with robust z-scores), `features` (JSON), `is_synthetic`.

### model_registry
`model_name`, `task`, `version`, `trained_at`, `metrics` (JSON), `params` (JSON), `artifact_path`,
`training_rows`, `training_is_synthetic`, `notes`.

### allocation_plans
`scenario`, `product_card_id`, `period`, `solver`, `status`, `total_units`, `total_cost`,
`expected_risk`, `expected_lead_time`, `allocations` (JSON), `created_at`.
