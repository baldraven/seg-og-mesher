-- Lua (Keep this comment, this is an indication for editor's 'run' command)
stl = scene_graph.objects.in_stl
stl.shader.surface_style = 'false'
stl.shader.clipping = 'false'


for i=1,scene_graph.nb_children-1 do
  scene_graph.ith_child(i).visible = false
end

for i=1,scene_graph.nb_children-1 do
  obj = scene_graph.ith_child(i)
  obj.visible = true

  obj.shader.painting = 'ATTRIBUTE'
  obj.shader.attribute = 'cells.label'
  obj.shader.autorange()

  obj.query_interface("OGF::MeshGrobFiltersCommands").set_filter_from_attribute({propagate="true", attribute="cells.label", filter="*;!0"})


  main.draw()
  main.render_area.update()
  name = string.format("%05.1f",i)
  print(name)
  main.render_area.snapshot('output/animation/'..name..'.png')
  obj.visible = false
end

 os.execute("convert -resize 40% -delay 10 -loop 0 $(\\ls output/animation/*.png | head -n -1) output/animation/temp.gif")
 os.execute("convert -resize 40% -delay 20 $(\\ls output/animation/*.png | tail -n 1) output/animation/last.gif")
 os.execute("convert -loop 0 output/animation/temp.gif output/animation/last.gif output/animation/1output.gif")
 os.execute("rm output/animation/temp.gif output/animation/last.gif")
 os.execute("rm output/animation/*.png")
