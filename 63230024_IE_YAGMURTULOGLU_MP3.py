import tkinter as tk
from tkinter import ttk, filedialog, messagebox, Toplevel
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
import seaborn as sns
import os
import numpy as np
import matplotlib.ticker as ticker

##Sources:
#https://matplotlib.org/3.3.4/api/backend_tkagg_api.html
#https://matplotlib.org/stable/gallery/user_interfaces/embedding_in_tk_sgskip.html
#https://github.com/ACES-SDG/my_practice
#https://www.geeksforgeeks.org/how-to-embed-matplotlib-charts-in-tkinter-gui/
#https://www.geeksforgeeks.org/how-to-create-a-pie-chart-in-python-using-matplotlib/
#https://www.geeksforgeeks.org/how-to-create-a-line-plot-in-python-using-matplotlib/

### Visual Data Explorer ###
# This program allows users to upload a CSV file, visualize the data using various plots (histogram, line plot, scatter plot, pie chart, heatmap), and apply filters to the data.
# The GUI is built using Tkinter, and the data visualization is done using Matplotlib and Seaborn.
# The program also provides descriptive statistics for the selected column and allows users to save the generated plots.


class DataModel:
    """Class that handles data operations and computations"""

    def __init__(self):
        self.data = None
        self.filtered_data = None
        self.filename = None
        self.columns = []
        self.numeric_columns = []
        self.categorical_columns = []

    def load_data(self, file_path):
        """Loads data from CSV file"""
        try:
            self.data = pd.read_csv(file_path)
            self.filtered_data = self.data.copy()
            self.filename = os.path.basename(file_path)

            self.columns = list(self.data.columns)
            self.numeric_columns = self.data.select_dtypes(include=['number']).columns.tolist()
            self.categorical_columns = list(set(self.columns) - set(self.numeric_columns))

            return True
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load data: {str(e)}")
            return False

    def get_statistics(self, column_name):
        """Calculate descriptive statistics for a column from filtered_data"""
        if self.filtered_data is None or self.filtered_data.empty:
            return None
        if column_name in self.numeric_columns:
            if column_name in self.filtered_data:
                stats = self.filtered_data[column_name].describe()
                return stats
        return None

    def apply_filter(self, column_name, min_val_str, max_val_str):
        """Filter data based on value range using the original data"""
        if self.data is None:
            messagebox.showerror("Error", "Please load data first.")
            return False

        try:
            current_data_to_filter = self.data.copy()

            min_val = None
            max_val = None

            if min_val_str:
                min_val = float(min_val_str)
            if max_val_str:
                max_val = float(max_val_str)

            if min_val is not None and max_val is not None:
                if min_val > max_val:
                    messagebox.showwarning("Warning", "Enter valid numeric filter values.")
                    return False

                self.filtered_data = current_data_to_filter[
                    (current_data_to_filter[column_name] >= min_val) &
                    (current_data_to_filter[column_name] <= max_val)
                ]
            elif min_val is not None:
                self.filtered_data = current_data_to_filter[current_data_to_filter[column_name] >= min_val]
            elif max_val is not None:
                self.filtered_data = current_data_to_filter[current_data_to_filter[column_name] <= max_val]
            else:
                self.filtered_data = self.data.copy()

            return True
        except ValueError:
            messagebox.showerror("Error", "Please enter valid numeric values for filtering.")
            return False
        except Exception as e:
            messagebox.showerror("Error", f"An error occurred while applying filter: {str(e)}")
            return False


class DataVisualizer:
    """Class that handles data visualization"""

    def __init__(self, data_model):
        self.data_model = data_model
        self.current_figure = None

    def _pre_plot_checks(self, column_names=None, requires_numeric=False, num_cols_needed_for_heatmap=0):
        """General checks before attempting to plot."""
        if self.data_model.filtered_data is None or self.data_model.filtered_data.empty:
            messagebox.showinfo("Info", "No data available to plot. Please load data or adjust filters.")
            return False

        if column_names:
            cols_to_check = [column_names] if isinstance(column_names, str) else column_names

            for col_name in cols_to_check:
                if col_name not in self.data_model.columns:
                    messagebox.showerror("Error", f"Column not found: {col_name}")
                    return False
                if requires_numeric and col_name not in self.data_model.numeric_columns:
                    messagebox.showerror("Error", f"This plot requires a numeric column. '{col_name}' is not numeric.")
                    return False
                if col_name not in self.data_model.filtered_data.columns:
                    messagebox.showinfo("Info", f"Column '{col_name}' is not in the currently filtered data (it might have been dropped or not present).")
                    return False
                if self.data_model.filtered_data[col_name].dropna().empty:
                    messagebox.showinfo("Info", f"No data points remaining for column '{col_name}' after removing NaNs from filtered data.")
                    return False

        if num_cols_needed_for_heatmap > 0:
            valid_numeric_cols_in_filtered_data = [
                col for col in self.data_model.numeric_columns
                if col in self.data_model.filtered_data.columns and not self.data_model.filtered_data[col].dropna().empty
            ]
            if len(valid_numeric_cols_in_filtered_data) < num_cols_needed_for_heatmap:
                messagebox.showerror("Error", f"Heatmap requires at least {num_cols_needed_for_heatmap} numeric columns with data after filtering.")
                return False
        return True

    def create_histogram(self, column_name):
        if not self._pre_plot_checks(column_name, requires_numeric=True): return None

        plot_data = self.data_model.filtered_data[column_name].dropna()

        fig, ax = plt.subplots(figsize=(8, 6))

        if column_name == 'Salary':
            min_val = 30000
            bin_step = 5000
            max_val = plot_data.max()
            custom_bins = np.arange(min_val, max_val + bin_step, bin_step)
            n, bins, patches = ax.hist(plot_data, bins=custom_bins, color='skyblue', edgecolor='black')
        else:
            n, bins, patches = ax.hist(plot_data, bins=10, color='skyblue', edgecolor='black')

        ax.set_title(f'Histogram of {column_name}')
        ax.set_xlabel(column_name)
        ax.set_ylabel('Frequency')

        if len(n) > 0:
            max_freq = n.max()
            ax.set_yticks(np.arange(0, max_freq + 0.6, 0.5))
            ax.yaxis.set_major_formatter(ticker.FormatStrFormatter('%g'))

        plt.tight_layout()

        self.current_figure = fig
        return fig

    def create_line_plot(self, column_name):
        if not self._pre_plot_checks(column_name, requires_numeric=True): return None

        data_series = self.data_model.filtered_data[column_name].dropna().reset_index(drop=True)

        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot(data_series.index, data_series.values, 'g-')
        ax.set_title(f'Line Plot of {column_name}')
        ax.set_xlabel('Index')
        ax.set_ylabel('Value')
        plt.tight_layout()

        self.current_figure = fig
        return fig

    def create_scatter_plot(self, x_column, y_column):
        if not self._pre_plot_checks([x_column, y_column], requires_numeric=True): return None

        plot_data = self.data_model.filtered_data[[x_column, y_column]].dropna()
        if plot_data.empty:
            messagebox.showinfo("Info", f"No data points remaining for scatter plot of '{x_column}' vs '{y_column}' after removing rows with NaNs.")
            return None

        fig, ax = plt.subplots(figsize=(8, 6))
        ax.scatter(plot_data[x_column], plot_data[y_column], color='blue', alpha=0.6)
        ax.set_title(f'Scatter Plot: {x_column} vs {y_column}')
        ax.set_xlabel(x_column)
        ax.set_ylabel(y_column)

        if y_column == 'Salary':
             ax.set_yticks([40000, 60000, 80000, 100000, 120000])
             ax.yaxis.set_major_formatter(ticker.StrMethodFormatter('{x:,.0f}'))

        plt.tight_layout()

        self.current_figure = fig
        return fig

    def create_pie_chart(self, column_name):
        if not self._pre_plot_checks(column_name, requires_numeric=False): return None

        value_counts = self.data_model.filtered_data[column_name].dropna().value_counts()

        if value_counts.empty:
             messagebox.showinfo("Info", f"No data points remaining for pie chart of '{column_name}' after removing NaNs.")
             return None

        fig, ax = plt.subplots(figsize=(8, 6))
        ax.pie(value_counts, labels=value_counts.index, autopct='%1.1f%%', shadow=True, startangle=90)
        ax.axis('equal')
        ax.set_title(f'Pie Chart of {column_name}')
        plt.tight_layout()

        self.current_figure = fig
        return fig

    def create_heatmap(self):
        if not self._pre_plot_checks(num_cols_needed_for_heatmap=2): return None

        valid_numeric_cols = [
            col for col in self.data_model.numeric_columns
            if col in self.data_model.filtered_data.columns and not self.data_model.filtered_data[col].dropna().empty
        ]
        if len(valid_numeric_cols) < 2:
               messagebox.showerror("Error", "Not enough numeric columns with data remaining after filtering for heatmap.")
               return None

        corr_matrix = self.data_model.filtered_data[valid_numeric_cols].corr()

        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', ax=ax, fmt=".2f")
        ax.set_title('Correlation Heatmap')
        plt.tight_layout()

        self.current_figure = fig
        return fig

    def save_plot(self, file_path):
        """Save the current plot to file"""
        if self.current_figure:
            try:
                self.current_figure.savefig(file_path, bbox_inches='tight')
                return True
            except Exception as e:
                messagebox.showerror("Error", f"Failed to save plot: {str(e)}")
        else:
            messagebox.showerror("Error", "No plot to save. Please generate a plot first.")
        return False


class GUI:
    """Class that handles the GUI components and interactions"""

    def __init__(self, root):
        self.root = root
        self.root.title("Visual Data Explorer")
        self.root.geometry("800x630")
        self.root.minsize(750, 580)

        self.data_model = DataModel()
        self.visualizer = DataVisualizer(self.data_model)

        self.selected_column_stats = tk.StringVar()
        self.min_value = tk.StringVar()
        self.max_value = tk.StringVar()
        self.scatter_x = tk.StringVar()
        self.scatter_y = tk.StringVar()
        self.pie_column = tk.StringVar()

        self.create_widgets()
        self.bind_events()

    def create_widgets(self):
        upload_frame = ttk.Frame(self.root)
        upload_frame.pack(fill=tk.X, padx=10, pady=(10,5))
        upload_btn = ttk.Button(upload_frame, text="Upload CSV", command=self.load_csv)
        upload_btn.pack(anchor=tk.CENTER)

        col_stats_frame = ttk.Frame(self.root)
        col_stats_frame.pack(fill=tk.X, padx=10, pady=5)
        ttk.Label(col_stats_frame, text="Select Column (for Stats/Histogram/Line):").pack(anchor=tk.CENTER)
        self.column_stats_dropdown = ttk.Combobox(col_stats_frame, textvariable=self.selected_column_stats, state="readonly", width=35)
        self.column_stats_dropdown.pack(anchor=tk.CENTER)

        self.stats_frame = ttk.Frame(self.root)
        self.stats_frame.pack(fill=tk.X, padx=10, pady=5)
        self.stats_text = tk.Text(self.stats_frame, height=10, width=45, state=tk.DISABLED, font=("Courier", 10))
        self.stats_text.pack(anchor='center', pady=5)

        filter_outer_frame = ttk.Frame(self.root)
        filter_outer_frame.pack(fill=tk.X, padx=10, pady=5)
        filter_controls_frame = ttk.Frame(filter_outer_frame)
        filter_controls_frame.pack(anchor=tk.CENTER)
        ttk.Label(filter_controls_frame, text="Value Range Filter (for selected numeric column):").pack(side=tk.LEFT)
        ttk.Entry(filter_controls_frame, textvariable=self.min_value, width=10).pack(side=tk.LEFT, padx=5)
        ttk.Entry(filter_controls_frame, textvariable=self.max_value, width=10).pack(side=tk.LEFT, padx=5)
        ttk.Button(filter_controls_frame, text="Apply Filter", command=self.apply_filter).pack(side=tk.LEFT, padx=10)

        plot_buttons_outer_frame = ttk.Frame(self.root)
        plot_buttons_outer_frame.pack(fill=tk.X, padx=10, pady=5)
        plot_buttons_inner_frame = ttk.Frame(plot_buttons_outer_frame)
        plot_buttons_inner_frame.pack(anchor=tk.CENTER)
        ttk.Button(plot_buttons_inner_frame, text="Histogram", command=self.run_create_histogram).pack(side=tk.LEFT, padx=5)
        ttk.Button(plot_buttons_inner_frame, text="Line Plot", command=self.run_create_line_plot).pack(side=tk.LEFT, padx=5)
        ttk.Button(plot_buttons_inner_frame, text="Scatter Plot", command=self.run_create_scatter_plot).pack(side=tk.LEFT, padx=5)
        ttk.Button(plot_buttons_inner_frame, text="Pie Chart", command=self.run_create_pie_chart).pack(side=tk.LEFT, padx=5)

        scatter_outer_frame = ttk.Frame(self.root)
        scatter_outer_frame.pack(fill=tk.X, padx=10, pady=5)
        scatter_controls_frame = ttk.Frame(scatter_outer_frame)
        scatter_controls_frame.pack(anchor=tk.CENTER)
        ttk.Label(scatter_controls_frame, text="Scatter X:").pack(side=tk.LEFT)
        self.scatter_x_dropdown = ttk.Combobox(scatter_controls_frame, textvariable=self.scatter_x, state="readonly", width=20)
        self.scatter_x_dropdown.pack(side=tk.LEFT, padx=5)
        ttk.Label(scatter_controls_frame, text="Scatter Y:").pack(side=tk.LEFT)
        self.scatter_y_dropdown = ttk.Combobox(scatter_controls_frame, textvariable=self.scatter_y, state="readonly", width=20)
        self.scatter_y_dropdown.pack(side=tk.LEFT, padx=5)

        pie_outer_frame = ttk.Frame(self.root)
        pie_outer_frame.pack(fill=tk.X, padx=10, pady=5)
        pie_controls_frame = ttk.Frame(pie_outer_frame)
        pie_controls_frame.pack(anchor=tk.CENTER)
        ttk.Label(pie_controls_frame, text="Pie Chart Column:").pack(side=tk.LEFT)
        self.pie_column_dropdown = ttk.Combobox(pie_controls_frame, textvariable=self.pie_column, state="readonly", width=25)
        self.pie_column_dropdown.pack(side=tk.LEFT, padx=5)

        heatmap_frame = ttk.Frame(self.root)
        heatmap_frame.pack(fill=tk.X, padx=10, pady=5)
        ttk.Button(heatmap_frame, text="Correlation Heatmap", command=self.run_create_heatmap).pack(anchor=tk.CENTER)

        save_frame = ttk.Frame(self.root)
        save_frame.pack(fill=tk.X, padx=10, pady=(10,10))
        ttk.Button(save_frame, text="Save Last Plot", command=self.save_plot).pack(anchor=tk.CENTER)

    def bind_events(self):
        self.column_stats_dropdown.bind("<<ComboboxSelected>>", self.on_stats_column_selected)

    def load_csv(self):
        file_path = filedialog.askopenfilename(
            title="Select CSV file",
            filetypes=[("CSV Files", "*.csv"), ("All Files", "*.*")]
        )
        if file_path:
            if self.data_model.load_data(file_path):
                self.update_all_column_dropdowns()
                messagebox.showinfo("Success", f"CSV file loaded: {self.data_model.filename}")
            else:
                self.clear_gui_on_load_fail()

    def clear_gui_on_load_fail(self):
        self.column_stats_dropdown['values'] = []
        self.selected_column_stats.set('')
        self.scatter_x_dropdown['values'] = []
        self.scatter_x.set('')
        self.scatter_y_dropdown['values'] = []
        self.scatter_y.set('')
        self.pie_column_dropdown['values'] = []
        self.pie_column.set('')

        self.stats_text.config(state=tk.NORMAL)
        self.stats_text.delete(1.0, tk.END)
        self.stats_text.insert(tk.END, "Load a CSV file to see statistics.")
        self.stats_text.config(state=tk.DISABLED)

        self.min_value.set('')
        self.max_value.set('')

        if self.data_model:
            self.data_model.data = None
            self.data_model.filtered_data = None
            self.data_model.columns = []
            self.data_model.numeric_columns = []
            self.data_model.categorical_columns = []
            self.data_model.filename = None

        if self.visualizer:
            self.visualizer.current_figure = None

    def update_all_column_dropdowns(self):
        numeric_cols = self.data_model.numeric_columns
        all_cols = self.data_model.columns

        self.column_stats_dropdown['values'] = numeric_cols
        if numeric_cols:
            self.selected_column_stats.set(numeric_cols[0])
        elif all_cols:
             self.selected_column_stats.set(all_cols[0])
        else:
            self.selected_column_stats.set('')

        self.scatter_x_dropdown['values'] = numeric_cols
        self.scatter_y_dropdown['values'] = numeric_cols
        if numeric_cols:
            self.scatter_x.set(numeric_cols[0])
            self.scatter_y.set(numeric_cols[0] if len(numeric_cols) == 1 else numeric_cols[min(1, len(numeric_cols)-1)])
        else:
            self.scatter_x.set('')
            self.scatter_y.set('')

        self.pie_column_dropdown['values'] = all_cols
        if self.data_model.categorical_columns:
             self.pie_column.set(self.data_model.categorical_columns[0])
        elif all_cols:
             self.pie_column.set(all_cols[0])
        else:
             self.pie_column.set('')

        self.display_statistics()

    def on_stats_column_selected(self, event=None):
        self.display_statistics()

    def display_statistics(self):
        column_name = self.selected_column_stats.get()
        self.stats_text.config(state=tk.NORMAL)
        self.stats_text.delete(1.0, tk.END)

        if not self.data_model.data is not None:
             self.stats_text.insert(tk.END, "Load a CSV file to see statistics.")
        elif not column_name:
            self.stats_text.insert(tk.END, "Select a column to view statistics.")
        elif column_name in self.data_model.numeric_columns:
            stats = self.data_model.get_statistics(column_name)
            if stats is not None:
                stats_str_header = f"Statistics for: {column_name}\n"
                stats_str_header += "-" * (len(stats_str_header) -1) + "\n"
                self.stats_text.insert(tk.END, stats_str_header)

                max_integer_width = 0
                processed_stats = []

                for key, value in stats.items():
                    if isinstance(value, (int, float)):
                        str_value = f"{value:.6f}"
                        if '.' in str_value:
                            integer_part, decimal_part = str_value.split('.', 1)
                            decimal_part_with_point = "." + decimal_part
                        else:
                            integer_part = str_value
                            decimal_part_with_point = ".000000"

                        if len(integer_part) > max_integer_width:
                            max_integer_width = len(integer_part)
                        processed_stats.append({'key': key, 'integer': integer_part, 'decimal': decimal_part_with_point})
                    else:
                        processed_stats.append({'key': key, 'value_str': str(value)})

                if max_integer_width == 0: max_integer_width = 1

                for item in processed_stats:
                    key_display = f"{item['key']:<8}"
                    if 'value_str' in item:
                        value_display = f"{item['value_str']}"
                    else:
                        integer_display = f"{item['integer']:>{max_integer_width}}"
                        value_display = f"{integer_display}{item['decimal']}"

                    self.stats_text.insert(tk.END, f"{key_display} {value_display}\n")
            else:
                self.stats_text.insert(tk.END, f"No statistics available for '{column_name}' (data might be empty or filtered out).")
        else:
            self.stats_text.insert(tk.END, f"'{column_name}' is not a numeric column.\nSelect a numeric column for statistics.")
        self.stats_text.config(state=tk.DISABLED)

    def apply_filter(self):
        if not self._check_data_loaded(): return

        column_to_filter_on = self.selected_column_stats.get()
        min_val_str = self.min_value.get().strip()
        max_val_str = self.max_value.get().strip()

        if not column_to_filter_on:
            messagebox.showerror("Error", "Please select a column to filter on (from the stats dropdown).")
            return
        if column_to_filter_on not in self.data_model.numeric_columns:
            messagebox.showerror("Error", f"Filtering is only supported on numeric columns. '{column_to_filter_on}' is not numeric.")
            return

        if not min_val_str and not max_val_str:
            if self.data_model.data is not None:
                self.data_model.filtered_data = self.data_model.data.copy()
                messagebox.showinfo("Filter Cleared", "Filter has been reset. Showing all data.")
                self.display_statistics()
            return

        success = self.data_model.apply_filter(column_to_filter_on, min_val_str, max_val_str)
        if success:
            self.display_statistics()
            num_rows = len(self.data_model.filtered_data)
            messagebox.showinfo("Filter Applied", f"Filter applied. {num_rows} rows remaining.")

    def display_plot_in_new_window(self, figure, plot_title="Plot Figure"):
        if figure is None: return

        plot_window = Toplevel(self.root)
        plot_window.title(plot_title)
        plot_window.geometry("800x650")

        canvas = FigureCanvasTkAgg(figure, master=plot_window)
        canvas_widget = canvas.get_tk_widget()
        canvas_widget.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        toolbar_frame = ttk.Frame(plot_window)
        toolbar_frame.pack(side=tk.BOTTOM, fill=tk.X, padx=5, pady=5)
        toolbar = NavigationToolbar2Tk(canvas, toolbar_frame)
        toolbar.update()

        plot_window.lift()
        plot_window.focus_force()

        def _on_plot_window_close():
            plt.close(figure)
            plot_window.destroy()
        plot_window.protocol("WM_DELETE_WINDOW", _on_plot_window_close)

    def _check_data_loaded(self):
        if self.data_model.data is None:
            messagebox.showerror("Error", "No data loaded. Please upload a CSV file first.")
            return False
        return True

    def run_create_histogram(self):
        if not self._check_data_loaded(): return
        selected_column = self.selected_column_stats.get()
        if not selected_column:
            messagebox.showerror("Error", "Please select a column for Histogram (from stats dropdown).")
            return
        fig = self.visualizer.create_histogram(selected_column)
        if fig: self.display_plot_in_new_window(fig, plot_title=fig.axes[0].get_title() or f"Histogram of {selected_column}")

    def run_create_line_plot(self):
        if not self._check_data_loaded(): return
        selected_column = self.selected_column_stats.get()
        if not selected_column:
            messagebox.showerror("Error", "Please select a column for Line Plot (from stats dropdown).")
            return
        fig = self.visualizer.create_line_plot(selected_column)
        if fig: self.display_plot_in_new_window(fig, plot_title=fig.axes[0].get_title() or f"Line Plot of {selected_column}")

    def run_create_scatter_plot(self):
        if not self._check_data_loaded(): return
        x_column = self.scatter_x.get()
        y_column = self.scatter_y.get()
        if not x_column or not y_column:
            messagebox.showerror("Error", "Please select X and Y columns for Scatter Plot.")
            return
        fig = self.visualizer.create_scatter_plot(x_column, y_column)
        if fig: self.display_plot_in_new_window(fig, plot_title=fig.axes[0].get_title() or f"Scatter: {x_column} vs {y_column}")

    def run_create_pie_chart(self):
        if not self._check_data_loaded(): return
        selected_column = self.pie_column.get()
        if not selected_column:
            messagebox.showerror("Error", "Please select a column for Pie Chart.")
            return
        fig = self.visualizer.create_pie_chart(selected_column)
        if fig: self.display_plot_in_new_window(fig, plot_title=fig.axes[0].get_title() or f"Pie Chart of {selected_column}")

    def run_create_heatmap(self):
        if not self._check_data_loaded(): return
        fig = self.visualizer.create_heatmap()
        if fig: self.display_plot_in_new_window(fig, plot_title=fig.axes[0].get_title() or "Correlation Heatmap")

    def save_plot(self):
        if not self.visualizer.current_figure:
            messagebox.showerror("Error", "No plot has been generated yet to save.")
            return

        suggested_filename = "plot"
        try:
            if hasattr(self.visualizer.current_figure, 'axes') and self.visualizer.current_figure.axes:
                title = self.visualizer.current_figure.axes[0].get_title()
                if title:
                    sanitized_title = "".join(c if (c.isalnum() or c in (' ', '_', '-')) else '_' for c in title).rstrip()
                    sanitized_title = sanitized_title.strip('_ -')
                    if sanitized_title:
                        suggested_filename = sanitized_title.replace(' ', '_')
        except Exception:
            suggested_filename = "plot"
            pass

        file_path = filedialog.asksaveasfilename(
            initialfile=suggested_filename,
            defaultextension=".png",
            filetypes=[("PNG Files", "*.png"), ("JPEG Files", "*.jpg"),
                       ("PDF Files", "*.pdf"), ("SVG Files", "*.svg"), ("All Files", "*.*")]
        )

        if file_path:
            success = self.visualizer.save_plot(file_path)
            if success:
                messagebox.showinfo("Success", f"Plot saved to {os.path.basename(file_path)}")

if __name__ == "__main__":
    root = tk.Tk()
    app = GUI(root)
    root.mainloop()