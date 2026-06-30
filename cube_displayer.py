import tkinter as tk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.figure as figure
import math


class Display:
    def __init__(
        self,
        cubes,
        num_displays=None,
        titles=None,
        colorbar_labels=None,
        suptitle=None,
        figsize=None,
        dpi=140,
    ):
        self.window = tk.Tk()

        self.cubes = list(cubes)
        self.num_displays = num_displays or len(self.cubes)

        if self.num_displays != len(self.cubes):
            raise ValueError("num_displays must match the number of cubes given")

        self.titles = titles or [""] * self.num_displays
        self.colorbar_labels = colorbar_labels or [""] * self.num_displays

        self.slice_index = 0
        self.max_slice = self.cubes[0].shape[2] - 1

        if figsize is None:
            figsize = (11, 5)

        self.fig = figure.Figure(
            figsize=figsize,
            dpi=dpi,
            constrained_layout=True
        )

        if suptitle:
            self.fig.suptitle(suptitle)

        rows, cols = self._grid_shape(self.num_displays)

        self.axes = []
        self.images = []
        self.color_bars = []

        for i, cube in enumerate(self.cubes):

            vmin = cube.min()
            vmax = cube.max()

            ax = self.fig.add_subplot(rows, cols, i + 1)

            img = ax.imshow(
                cube[:, :, self.slice_index],
                origin="lower",
                vmin=vmin,
                vmax=vmax
            )

            cb = self.fig.colorbar(
                img,
                ax=ax,
                fraction=0.046,
                pad=0.04,
                shrink=0.8
            )
            self.axes.append(ax)
            self.images.append(img)
            self.color_bars.append(cb)

        self.canvas = FigureCanvasTkAgg(self.fig, master=self.window)

        self.slider = tk.Scale(
            self.window,
            from_=0,
            to=self.max_slice,
            orient=tk.HORIZONTAL,
            command=lambda v: self.update_display()
        )
        self.slider.set(0)

        self.window.bind("<Left>", self.prev_slice)
        self.window.bind("<Right>", self.next_slice)

        self.canvas.get_tk_widget().grid(row=0, column=0)
        self.slider.grid(row=1, column=0)

        self.canvas.draw()
        self.window.mainloop()

    def _grid_shape(self, n):
        cols = math.ceil(math.sqrt(n))
        rows = math.ceil(n / cols)
        return rows, cols

    def update_display(self):
        self.slice_index = self.slider.get()

        for cube, img in zip(self.cubes, self.images):
            data = cube[:, :, self.slice_index]
            img.set_data(data)

        self.canvas.draw_idle()
         

       

    def prev_slice(self, event=None):
        val = max(0, self.slider.get() - 1)
        self.slider.set(val)

    def next_slice(self, event=None):
        val = min(self.max_slice, self.slider.get() + 1)
        self.slider.set(val)
